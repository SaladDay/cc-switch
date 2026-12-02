pub mod backend;
pub mod catalog;
pub mod discovery;
pub mod domain;
pub mod engine_installer;
pub mod gguf_downloader;
pub mod hardware;
pub mod provider_upsert;
pub mod runtime;
pub mod ssh_deploy;
pub mod types;

#[cfg(test)]
mod tests;

#[derive(Clone, Debug)]
pub struct CancellationToken {
    rx: tokio::sync::watch::Receiver<bool>,
}

impl CancellationToken {
    pub fn from_watch(rx: tokio::sync::watch::Receiver<bool>) -> Self {
        Self { rx }
    }

    #[cfg(test)]
    pub fn channel() -> (tokio::sync::watch::Sender<bool>, Self) {
        let (tx, rx) = tokio::sync::watch::channel(false);
        (tx, Self { rx })
    }

    pub fn never() -> Self {
        let (_tx, rx) = tokio::sync::watch::channel(false);
        Self { rx }
    }

    pub fn is_cancelled(&self) -> bool {
        *self.rx.borrow()
    }

    pub async fn cancelled(&self) {
        let mut rx = self.rx.clone();
        if *rx.borrow() {
            return;
        }
        while rx.changed().await.is_ok() {
            if *rx.borrow() {
                return;
            }
        }
        std::future::pending::<()>().await;
    }
}

use std::sync::Arc;
use tauri::AppHandle;

use crate::error::AppError;
use crate::store::AppState;

use backend::{InProcessLocalBackend, LocalModelHostBackend};
use types::{
    BindToolsRequest, BindToolsResult, DeployRequest, DeployStartResponse, DeviceNodeDto,
    LocalModelsOverview, LocalServiceTestResult, RemoveServiceRequest, SshScanRequest,
    SshScanResult,
};

pub struct LocalModelsService {
    backend: Arc<InProcessLocalBackend>,
}

impl Default for LocalModelsService {
    fn default() -> Self {
        Self::new()
    }
}

impl LocalModelsService {
    pub fn new() -> Self {
        Self {
            backend: Arc::new(InProcessLocalBackend::new()),
        }
    }

    pub async fn get_overview(&self, state: &AppState) -> Result<LocalModelsOverview, AppError> {
        self.backend.get_overview(state).await
    }

    pub async fn select_device(&self, device_id: &str) -> Result<(), AppError> {
        self.backend.select_device(device_id).await
    }

    pub async fn scan_ssh_device(&self, req: SshScanRequest) -> Result<SshScanResult, AppError> {
        self.backend.scan_ssh_device(req).await
    }

    pub async fn add_ssh_device(&self, req: SshScanRequest) -> Result<DeviceNodeDto, AppError> {
        self.backend.add_ssh_device(req).await
    }

    pub async fn remove_ssh_device(
        &self,
        state: &AppState,
        device_id: &str,
    ) -> Result<(), AppError> {
        self.backend.remove_ssh_device(state, device_id).await
    }

    pub async fn start_deploy(
        &self,
        state: AppState,
        app_handle: Option<AppHandle>,
        req: DeployRequest,
    ) -> Result<DeployStartResponse, AppError> {
        self.backend.start_deploy(state, app_handle, req).await
    }

    pub async fn cancel_deploy(&self, job_id: &str) -> Result<bool, AppError> {
        self.backend.cancel_deploy(job_id).await
    }

    pub async fn start_service(&self, state: &AppState, source_id: &str) -> Result<(), AppError> {
        self.backend.start_service(state, source_id).await
    }

    pub async fn stop_service(&self, state: &AppState, source_id: &str) -> Result<(), AppError> {
        self.backend.stop_service(state, source_id).await
    }

    pub async fn test_service(
        &self,
        state: &AppState,
        source_id: &str,
    ) -> Result<LocalServiceTestResult, AppError> {
        self.backend.test_service(state, source_id).await
    }

    pub async fn remove_service(
        &self,
        state: &AppState,
        req: RemoveServiceRequest,
    ) -> Result<(), AppError> {
        self.backend.remove_service(state, req).await
    }

    pub async fn set_keep_alive(&self, source_id: &str, keep_alive: bool) -> Result<(), AppError> {
        self.backend.set_keep_alive(source_id, keep_alive).await
    }

    pub async fn bind_tools(
        &self,
        state: &AppState,
        req: BindToolsRequest,
    ) -> Result<BindToolsResult, AppError> {
        self.backend.bind_tools(state, req).await
    }

    pub async fn reconcile_on_startup(&self, state: AppState) {
        self.backend.reconcile_on_startup(state).await;
    }

    pub async fn shutdown_non_keepalive(&self) {
        self.backend.shutdown_non_keepalive().await;
    }
}
