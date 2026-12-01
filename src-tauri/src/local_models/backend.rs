use crate::error::AppError;
use crate::store::AppState;
use tauri::AppHandle;

use super::catalog::discover_models_for_device;
use super::discovery::discover_services;
use super::domain::MIN_CODING_CONTEXT_TOKENS;
use super::hardware::{
    load_nodes_state, probe_local_device, probe_ssh_device, save_nodes_state, PersistedSshNode,
};
use super::provider_upsert::apply_bindings_for_service;
use super::runtime::LocalRuntimeManager;
use super::types::{
    BindToolsRequest, BindToolsResult, DeployRequest, DeployStartResponse, DeviceKind,
    DeviceNodeDto, HardwareVendor, LocalEngine, LocalModelsOverview, OsFamily,
    RemoveServiceRequest, SshScanRequest, SshScanResult, UpgradeContextResult,
};

#[allow(async_fn_in_trait)]
pub trait LocalModelHostBackend: Send + Sync {
    async fn get_overview(&self, state: &AppState) -> Result<LocalModelsOverview, AppError>;
    async fn select_device(&self, device_id: &str) -> Result<(), AppError>;
    async fn scan_ssh_device(&self, req: SshScanRequest) -> Result<SshScanResult, AppError>;
    async fn add_ssh_device(&self, req: SshScanRequest) -> Result<DeviceNodeDto, AppError>;
    async fn remove_ssh_device(&self, device_id: &str) -> Result<(), AppError>;
    async fn start_deploy(
        &self,
        state: AppState,
        app_handle: Option<AppHandle>,
        req: DeployRequest,
    ) -> Result<DeployStartResponse, AppError>;
    async fn cancel_deploy(&self, job_id: &str) -> Result<bool, AppError>;
    async fn upgrade_context(
        &self,
        state: &AppState,
        source_id: &str,
    ) -> Result<UpgradeContextResult, AppError>;
    async fn start_service(&self, source_id: &str) -> Result<(), AppError>;
    async fn stop_service(&self, source_id: &str) -> Result<(), AppError>;
    async fn remove_service(
        &self,
        state: &AppState,
        req: RemoveServiceRequest,
    ) -> Result<(), AppError>;
    async fn set_keep_alive(&self, source_id: &str, keep_alive: bool) -> Result<(), AppError>;
    async fn bind_tools(
        &self,
        state: &AppState,
        req: BindToolsRequest,
    ) -> Result<BindToolsResult, AppError>;
    async fn shutdown_non_keepalive(&self);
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
        let mut nodes_state = load_nodes_state();
        let local = probe_local_device();
        let mut devices = vec![local];

        let mut ssh_dirty = false;
        for ssh in &mut nodes_state.ssh_nodes {
            if let Some(cached) = &ssh.cached {
                devices.push(cached.clone());
            } else {
                match probe_ssh_device(&ssh.device_id, &ssh.target, Some(&ssh.display_name)) {
                    Ok(scanned) => {
                        ssh.cached = Some(scanned.clone());
                        ssh_dirty = true;
                        devices.push(scanned);
                    }
                    Err(err) => {
                        devices.push(DeviceNodeDto {
                            device_id: ssh.device_id.clone(),
                            display_name: ssh.display_name.clone(),
                            kind: DeviceKind::Ssh,
                            vendor: HardwareVendor::Nvidia,
                            os_family: OsFamily::Linux,
                            matched_sku_id: None,
                            ssh_target: Some(ssh.target.clone()),
                            reachable: false,
                            error_message: Some(err.to_string()),
                            memory_pool_gb: 24.0,
                            total_memory_gb: 24.0,
                            memory_bandwidth_gbps: 600.0,
                            gpus: Vec::new(),
                            engines: Vec::new(),
                        });
                    }
                }
            }
        }
        if ssh_dirty {
            let _ = save_nodes_state(&nodes_state);
        }

        let active_id = if devices.iter().any(|d| d.device_id == nodes_state.active_device_id) {
            nodes_state.active_device_id
        } else {
            "local".to_string()
        };

        (active_id, devices)
    }
}

impl LocalModelHostBackend for InProcessLocalBackend {
    async fn get_overview(&self, state: &AppState) -> Result<LocalModelsOverview, AppError> {
        let (active_device_id, devices) = self.build_devices().await;
        let services = discover_services(&state.db, &active_device_id).await?;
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
        })
    }

    async fn select_device(&self, device_id: &str) -> Result<(), AppError> {
        let mut nodes_state = load_nodes_state();
        if device_id != "local"
            && !nodes_state
                .ssh_nodes
                .iter()
                .any(|n| n.device_id == device_id)
        {
            return Err(AppError::InvalidInput(format!(
                "Unknown device: {device_id}"
            )));
        }
        nodes_state.active_device_id = device_id.to_string();
        save_nodes_state(&nodes_state)
    }

    async fn scan_ssh_device(&self, req: SshScanRequest) -> Result<SshScanResult, AppError> {
        let temp_id = format!(
            "ssh-{}",
            &uuid::Uuid::new_v4().simple().to_string()[..8]
        );
        let device = probe_ssh_device(&temp_id, &req.target, req.display_name.as_deref())?;
        Ok(SshScanResult { device })
    }

    async fn add_ssh_device(&self, req: SshScanRequest) -> Result<DeviceNodeDto, AppError> {
        let device_id = format!(
            "ssh-{}",
            &uuid::Uuid::new_v4().simple().to_string()[..8]
        );
        let device = probe_ssh_device(&device_id, &req.target, req.display_name.as_deref())?;
        let mut nodes_state = load_nodes_state();
        nodes_state.ssh_nodes.push(PersistedSshNode {
            device_id: device.device_id.clone(),
            display_name: device.display_name.clone(),
            target: req.target.trim().to_string(),
            cached: Some(device.clone()),
        });
        nodes_state.active_device_id = device.device_id.clone();
        save_nodes_state(&nodes_state)?;
        Ok(device)
    }

    async fn remove_ssh_device(&self, device_id: &str) -> Result<(), AppError> {
        let mut nodes_state = load_nodes_state();
        nodes_state.ssh_nodes.retain(|n| n.device_id != device_id);
        if nodes_state.active_device_id == device_id {
            nodes_state.active_device_id = "local".to_string();
        }
        save_nodes_state(&nodes_state)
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

    async fn upgrade_context(
        &self,
        state: &AppState,
        source_id: &str,
    ) -> Result<UpgradeContextResult, AppError> {
        let services = discover_services(&state.db, "local").await?;
        let target_service = services
            .into_iter()
            .find(|s| s.source_id == source_id)
            .ok_or_else(|| {
                AppError::InvalidInput(format!("Local service '{source_id}' not found"))
            })?;

        if target_service.engine != LocalEngine::Ollama {
            return Err(AppError::InvalidInput(
                "Context upgrade is only required for Ollama services".into(),
            ));
        }

        self.runtime
            .upgrade_ollama_context(
                &target_service.endpoint_url,
                &target_service.served_name,
                MIN_CODING_CONTEXT_TOKENS,
            )
            .await
    }

    async fn start_service(&self, source_id: &str) -> Result<(), AppError> {
        self.runtime.start_service(source_id).await
    }

    async fn stop_service(&self, source_id: &str) -> Result<(), AppError> {
        self.runtime.stop_service(source_id).await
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
            target_service.source_id = up.new_source_id.clone();
            target_service.served_name = up.new_served_name.clone();
            target_service.effective_context = up.effective_context;
            target_service.needs_context_upgrade = false;
            upgraded_context = true;
        }

        let (bound_tools, warnings) =
            apply_bindings_for_service(state, &target_service, &req.target_apps)?;

        Ok(BindToolsResult {
            source_id: req.source_id,
            upgraded_context,
            effective_source_id: target_service.source_id,
            bound_tools,
            warnings,
        })
    }

    async fn shutdown_non_keepalive(&self) {
        self.runtime.shutdown_non_keepalive().await;
    }
}
