use std::collections::{HashMap, HashSet};
use std::time::Duration;

use crate::error::AppError;
use crate::store::AppState;
use tauri::AppHandle;

use super::catalog::discover_models_for_device;
use super::discovery::{discover_services, upsert_persisted_service, PersistedServiceRecord};
use super::domain::MIN_CODING_CONTEXT_TOKENS;
use super::hardware::{
    load_nodes_state, probe_local_device, probe_ssh_device_snapshot_async, update_nodes_state,
    validate_ssh_target, PersistedSshNode,
};
use super::provider_upsert::{apply_bindings_for_service, unbind_and_cleanup_source};
use super::runtime::LocalRuntimeManager;
use super::ssh_deploy::{
    container_name_for_source, inspect_remote_managed_containers, RemoteContainerInfo,
};
use super::types::{
    BindToolsRequest, BindToolsResult, DeployRequest, DeployStartResponse, DeviceKind,
    DeviceNodeDto, HardwareVendor, LocalEngine, LocalModelsOverview, LocalServiceTestResult,
    OsFamily, RemoveServiceRequest, ServiceStatus, SshScanRequest, SshScanResult,
};

pub trait LocalModelHostBackend: Send + Sync {
    fn get_overview(
        &self,
        state: &AppState,
    ) -> impl std::future::Future<Output = Result<LocalModelsOverview, AppError>> + Send;
    fn select_device(
        &self,
        device_id: &str,
    ) -> impl std::future::Future<Output = Result<(), AppError>> + Send;
    fn scan_ssh_device(
        &self,
        req: SshScanRequest,
    ) -> impl std::future::Future<Output = Result<SshScanResult, AppError>> + Send;
    fn add_ssh_device(
        &self,
        req: SshScanRequest,
    ) -> impl std::future::Future<Output = Result<DeviceNodeDto, AppError>> + Send;
    fn remove_ssh_device(
        &self,
        state: &AppState,
        device_id: &str,
    ) -> impl std::future::Future<Output = Result<(), AppError>> + Send;
    fn start_deploy(
        &self,
        state: AppState,
        app_handle: Option<AppHandle>,
        req: DeployRequest,
    ) -> impl std::future::Future<Output = Result<DeployStartResponse, AppError>> + Send;
    fn cancel_deploy(
        &self,
        job_id: &str,
    ) -> impl std::future::Future<Output = Result<bool, AppError>> + Send;
    fn start_service(
        &self,
        state: &AppState,
        source_id: &str,
    ) -> impl std::future::Future<Output = Result<(), AppError>> + Send;
    fn stop_service(
        &self,
        state: &AppState,
        source_id: &str,
    ) -> impl std::future::Future<Output = Result<(), AppError>> + Send;
    fn remove_service(
        &self,
        state: &AppState,
        req: RemoveServiceRequest,
    ) -> impl std::future::Future<Output = Result<(), AppError>> + Send;
    fn set_keep_alive(
        &self,
        source_id: &str,
        keep_alive: bool,
    ) -> impl std::future::Future<Output = Result<(), AppError>> + Send;
    fn bind_tools(
        &self,
        state: &AppState,
        req: BindToolsRequest,
    ) -> impl std::future::Future<Output = Result<BindToolsResult, AppError>> + Send;
    fn test_service(
        &self,
        state: &AppState,
        source_id: &str,
    ) -> impl std::future::Future<Output = Result<LocalServiceTestResult, AppError>> + Send;
    fn shutdown_non_keepalive(&self) -> impl std::future::Future<Output = ()> + Send;
    fn reconcile_on_startup(&self, state: AppState)
        -> impl std::future::Future<Output = ()> + Send;
}

#[derive(Default)]
pub struct InProcessLocalBackend {
    runtime: LocalRuntimeManager,
}

impl InProcessLocalBackend {
    pub fn new() -> Self {
        Self {
            runtime: LocalRuntimeManager::new(),
        }
    }

    async fn build_devices(&self) -> (String, Vec<DeviceNodeDto>) {
        let nodes_state = load_nodes_state();
        let local_fut = tokio::task::spawn_blocking(probe_local_device);
        let ssh_futs = nodes_state.ssh_nodes.iter().map(|ssh| {
            let dev_id = ssh.device_id.clone();
            let target = ssh.target.clone();
            let disp = ssh.display_name.clone();
            async move {
                let res = tokio::time::timeout(
                    Duration::from_secs(7),
                    probe_ssh_device_snapshot_async(&dev_id, &target, Some(&disp)),
                )
                .await;
                (dev_id, res)
            }
        });
        let (local_res, ssh_results) = tokio::join!(local_fut, futures::future::join_all(ssh_futs));
        let local = local_res.unwrap_or_else(|_| probe_local_device());
        let mut devices = vec![local];

        let mut updated_cache: HashMap<String, DeviceNodeDto> = HashMap::new();
        for (ssh, (_, probe_res)) in nodes_state.ssh_nodes.iter().zip(ssh_results) {
            match probe_res {
                Ok(Ok(snapshot)) => {
                    updated_cache.insert(ssh.device_id.clone(), snapshot.device.clone());
                    devices.push(snapshot.device);
                }
                Ok(Err(err)) => {
                    devices.push(unreachable_ssh_node(ssh, err.to_string()));
                }
                Err(_) => {
                    devices.push(unreachable_ssh_node(
                        ssh,
                        format!("SSH probe timed out for {}", ssh.target),
                    ));
                }
            }
        }

        if !updated_cache.is_empty() {
            let _ = update_nodes_state(|state| {
                for node in &mut state.ssh_nodes {
                    if let Some(cached) = updated_cache.remove(&node.device_id) {
                        node.cached = Some(cached);
                    }
                }
                Ok(())
            });
        }

        let active_id = if devices
            .iter()
            .any(|d| d.device_id == nodes_state.active_device_id)
        {
            nodes_state.active_device_id
        } else {
            "local".to_string()
        };

        (active_id, devices)
    }

    async fn refresh_remote_service_statuses(
        &self,
        devices: &[DeviceNodeDto],
        services: &mut [super::types::LocalServiceDto],
    ) {
        let reachable_by_target: HashMap<&str, bool> = devices
            .iter()
            .filter_map(|d| d.ssh_target.as_deref().map(|t| (t, d.reachable)))
            .collect();

        let pending_targets: HashSet<String> = services
            .iter()
            .filter(|s| s.is_remote && s.status != ServiceStatus::Running)
            .filter_map(|s| s.ssh_target.clone())
            .collect();

        let mut containers_by_target: HashMap<String, Option<Vec<RemoteContainerInfo>>> =
            HashMap::new();
        let mut targets_to_probe = Vec::new();
        for target in pending_targets {
            if reachable_by_target.get(target.as_str()) == Some(&false) {
                containers_by_target.insert(target, None);
            } else {
                targets_to_probe.push(target);
            }
        }

        let probe_futs = targets_to_probe.into_iter().map(|target| async move {
            let res = tokio::time::timeout(
                Duration::from_secs(6),
                inspect_remote_managed_containers(&target),
            )
            .await;
            (target, res)
        });
        for (target, res) in futures::future::join_all(probe_futs).await {
            match res {
                Ok(Ok(list)) => {
                    containers_by_target.insert(target, Some(list));
                }
                _ => {
                    containers_by_target.insert(target, None);
                }
            }
        }

        for svc in services.iter_mut() {
            if !svc.is_remote || svc.status == ServiceStatus::Running {
                continue;
            }
            let Some(target) = svc.ssh_target.as_deref() else {
                continue;
            };
            match containers_by_target.get(target) {
                Some(Some(list)) => {
                    let expected_name = container_name_for_source(&svc.source_id);
                    let found = list.iter().find(|c| {
                        c.source_id.as_deref() == Some(svc.source_id.as_str())
                            || c.name == expected_name
                    });
                    svc.status = match found {
                        Some(info) if info.running => ServiceStatus::TunnelDisconnected,
                        Some(_) | None => ServiceStatus::Stopped,
                    };
                }
                Some(None) => {
                    svc.status = ServiceStatus::Error;
                }
                None => {}
            }
        }
    }
}

fn unreachable_ssh_node(ssh: &PersistedSshNode, error_message: String) -> DeviceNodeDto {
    if let Some(mut cached) = ssh.cached.clone() {
        cached.reachable = false;
        cached.error_message = Some(error_message);
        return cached;
    }
    DeviceNodeDto {
        device_id: ssh.device_id.clone(),
        display_name: ssh.display_name.clone(),
        kind: DeviceKind::Ssh,
        vendor: HardwareVendor::Nvidia,
        os_family: OsFamily::Linux,
        matched_sku_id: None,
        ssh_target: Some(ssh.target.clone()),
        reachable: false,
        error_message: Some(error_message),
        runtime_warning: None,
        memory_pool_gb: 0.0,
        total_memory_gb: 0.0,
        memory_bandwidth_gbps: 0.0,
        gpus: Vec::new(),
        engines: Vec::new(),
    }
}

impl LocalModelHostBackend for InProcessLocalBackend {
    async fn get_overview(&self, state: &AppState) -> Result<LocalModelsOverview, AppError> {
        let (active_device_id, devices) = self.build_devices().await;
        let mut services = discover_services(&state.db, &active_device_id).await?;
        self.refresh_remote_service_statuses(&devices, &mut services)
            .await;
        let active_device = devices
            .iter()
            .find(|d| d.device_id == active_device_id)
            .unwrap_or(&devices[0]);
        let discover_models = discover_models_for_device(active_device, &services);

        Ok(LocalModelsOverview {
            active_device_id,
            devices,
            discover_models,
            services,
            active_deploys: self.runtime.active_deploy_snapshots().await,
        })
    }

    async fn select_device(&self, device_id: &str) -> Result<(), AppError> {
        let target_id = device_id.to_string();
        update_nodes_state(|nodes_state| {
            if target_id != "local"
                && !nodes_state
                    .ssh_nodes
                    .iter()
                    .any(|n| n.device_id == target_id)
            {
                return Err(AppError::InvalidInput(format!(
                    "Unknown device: {target_id}"
                )));
            }
            nodes_state.active_device_id = target_id;
            Ok(())
        })
    }

    async fn scan_ssh_device(&self, req: SshScanRequest) -> Result<SshScanResult, AppError> {
        let temp_id = format!("ssh-{}", &uuid::Uuid::new_v4().simple().to_string()[..8]);
        let snapshot =
            probe_ssh_device_snapshot_async(&temp_id, &req.target, req.display_name.as_deref())
                .await?;
        Ok(SshScanResult {
            device: snapshot.device,
        })
    }

    async fn add_ssh_device(&self, req: SshScanRequest) -> Result<DeviceNodeDto, AppError> {
        let device_id = format!("ssh-{}", &uuid::Uuid::new_v4().simple().to_string()[..8]);
        let snapshot =
            probe_ssh_device_snapshot_async(&device_id, &req.target, req.display_name.as_deref())
                .await?;
        let device = snapshot.device;
        let canonical_target = validate_ssh_target(&req.target)?;
        let cache_dir = req
            .cache_dir
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let registry_mirror = req
            .registry_mirror
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let hf_endpoint = req
            .hf_endpoint
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let dev_clone = device.clone();
        update_nodes_state(|nodes_state| {
            nodes_state.ssh_nodes.push(PersistedSshNode {
                device_id: dev_clone.device_id.clone(),
                display_name: dev_clone.display_name.clone(),
                target: canonical_target,
                cache_dir,
                registry_mirror,
                hf_endpoint,
                cached: Some(dev_clone),
            });
            nodes_state.active_device_id = device.device_id.clone();
            Ok(())
        })?;
        Ok(device)
    }

    async fn remove_ssh_device(&self, state: &AppState, device_id: &str) -> Result<(), AppError> {
        let services: Vec<_> = super::discovery::load_persisted_services()
            .into_iter()
            .filter(|rec| rec.device_id == device_id)
            .collect();
        for rec in services {
            if let Err(err) = self
                .runtime
                .remove_service(state, &rec.source_id, false)
                .await
            {
                log::warn!(
                    "[local_models:{}] failed cleaning up SSH service on device removal: {err}",
                    rec.source_id
                );
            }
        }

        let target_id = device_id.to_string();
        update_nodes_state(|nodes_state| {
            nodes_state.ssh_nodes.retain(|n| n.device_id != target_id);
            if nodes_state.active_device_id == target_id {
                nodes_state.active_device_id = "local".to_string();
            }
            Ok(())
        })
    }

    async fn start_deploy(
        &self,
        state: AppState,
        app_handle: Option<AppHandle>,
        req: DeployRequest,
    ) -> Result<DeployStartResponse, AppError> {
        self.runtime.start_deploy(state, app_handle, req).await
    }

    async fn cancel_deploy(&self, job_id: &str) -> Result<bool, AppError> {
        self.runtime.cancel_deploy(job_id).await
    }

    async fn start_service(&self, state: &AppState, source_id: &str) -> Result<(), AppError> {
        self.runtime.start_service(state, source_id).await
    }

    async fn stop_service(&self, state: &AppState, source_id: &str) -> Result<(), AppError> {
        self.runtime.stop_service(state, source_id).await
    }

    async fn remove_service(
        &self,
        state: &AppState,
        req: RemoveServiceRequest,
    ) -> Result<(), AppError> {
        self.runtime
            .remove_service(state, &req.source_id, req.delete_weights)
            .await
    }

    async fn set_keep_alive(&self, source_id: &str, keep_alive: bool) -> Result<(), AppError> {
        self.runtime.set_keep_alive(source_id, keep_alive).await
    }

    async fn bind_tools(
        &self,
        state: &AppState,
        req: BindToolsRequest,
    ) -> Result<BindToolsResult, AppError> {
        let services = discover_services(&state.db, "local").await?;
        let mut target_service = services
            .into_iter()
            .find(|s| s.source_id == req.source_id)
            .ok_or_else(|| {
                AppError::InvalidInput(format!(
                    "Local service '{}' not found; refresh local services and try again",
                    req.source_id
                ))
            })?;

        if !req.target_apps.is_empty()
            && !matches!(
                target_service.status,
                ServiceStatus::Running | ServiceStatus::External
            )
        {
            return Err(AppError::InvalidInput(format!(
                "Service '{}' must be running before binding coding tools",
                target_service.display_name
            )));
        }

        let mut upgraded_context = false;
        if target_service.engine == LocalEngine::Ollama
            && target_service.needs_context_upgrade
            && !req.target_apps.is_empty()
        {
            let up = self
                .runtime
                .upgrade_ollama_context(
                    &target_service.endpoint_url,
                    &target_service.served_name,
                    MIN_CODING_CONTEXT_TOKENS,
                )
                .await?;
            let old_source_id = up.old_source_id.clone();
            upsert_persisted_service(PersistedServiceRecord {
                source_id: up.new_source_id.clone(),
                device_id: target_service.device_id.clone(),
                display_name: target_service.display_name.clone(),
                served_name: up.new_served_name.clone(),
                model_id: target_service.model_id.clone(),
                engine: LocalEngine::Ollama,
                endpoint_url: target_service.endpoint_url.clone(),
                effective_context: up.effective_context,
                weight_gb: target_service.weight_gb,
                managed: true,
                keep_alive: true,
                recipe_id: None,
                is_remote: target_service.is_remote,
                ssh_target: target_service.ssh_target.clone(),
                remote_container_name: None,
                remote_port: None,
                gpu_indices: target_service.gpu_indices.clone(),
                local_model_path: None,
                pid: None,
            })?;
            target_service.source_id = up.new_source_id;
            target_service.served_name = up.new_served_name;
            target_service.effective_context = up.effective_context;
            target_service.needs_context_upgrade = false;
            target_service.managed = true;
            if old_source_id != target_service.source_id {
                let _ = unbind_and_cleanup_source(state, &old_source_id, false).await;
            }
            upgraded_context = true;
        }

        let (bound_tools, warnings) =
            apply_bindings_for_service(state, &target_service, &req.target_apps).await?;

        Ok(BindToolsResult {
            source_id: req.source_id,
            upgraded_context,
            effective_source_id: target_service.source_id,
            bound_tools,
            warnings,
        })
    }

    async fn test_service(
        &self,
        state: &AppState,
        source_id: &str,
    ) -> Result<LocalServiceTestResult, AppError> {
        self.runtime.test_service(state, source_id).await
    }

    async fn shutdown_non_keepalive(&self) {
        self.runtime.shutdown_non_keepalive().await;
    }

    async fn reconcile_on_startup(&self, state: AppState) {
        self.runtime.reconcile_on_startup(state).await;
    }
}
