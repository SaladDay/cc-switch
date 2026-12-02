use tauri::{AppHandle, State};

use crate::local_models::types::{
    BindToolsRequest, BindToolsResult, DeployRequest, DeployStartResponse, DeviceNodeDto,
    LocalModelsOverview, LocalServiceTestResult, RemoveServiceRequest, SshScanRequest,
    SshScanResult,
};
use crate::store::AppState;

#[tauri::command]
pub async fn local_models_get_overview(
    state: State<'_, AppState>,
) -> Result<LocalModelsOverview, String> {
    state
        .local_models
        .get_overview(state.inner())
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn local_models_select_device(
    state: State<'_, AppState>,
    device_id: String,
) -> Result<(), String> {
    state
        .local_models
        .select_device(&device_id)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn local_models_scan_ssh_device(
    state: State<'_, AppState>,
    request: SshScanRequest,
) -> Result<SshScanResult, String> {
    state
        .local_models
        .scan_ssh_device(request)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn local_models_add_ssh_device(
    state: State<'_, AppState>,
    request: SshScanRequest,
) -> Result<DeviceNodeDto, String> {
    state
        .local_models
        .add_ssh_device(request)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn local_models_remove_ssh_device(
    state: State<'_, AppState>,
    device_id: String,
) -> Result<(), String> {
    state
        .local_models
        .remove_ssh_device(&state, &device_id)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn local_models_start_deploy(
    state: State<'_, AppState>,
    app: AppHandle,
    request: DeployRequest,
) -> Result<DeployStartResponse, String> {
    state
        .local_models
        .start_deploy(state.inner().clone(), Some(app), request)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn local_models_cancel_deploy(
    state: State<'_, AppState>,
    job_id: String,
) -> Result<bool, String> {
    state
        .local_models
        .cancel_deploy(&job_id)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn local_models_start_service(
    state: State<'_, AppState>,
    source_id: String,
) -> Result<(), String> {
    state
        .local_models
        .start_service(state.inner(), &source_id)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn local_models_stop_service(
    state: State<'_, AppState>,
    source_id: String,
) -> Result<(), String> {
    state
        .local_models
        .stop_service(state.inner(), &source_id)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn local_models_remove_service(
    state: State<'_, AppState>,
    request: RemoveServiceRequest,
) -> Result<(), String> {
    state
        .local_models
        .remove_service(state.inner(), request)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn local_models_set_keep_alive(
    state: State<'_, AppState>,
    source_id: String,
    keep_alive: bool,
) -> Result<(), String> {
    state
        .local_models
        .set_keep_alive(&source_id, keep_alive)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn local_models_bind_tools(
    state: State<'_, AppState>,
    request: BindToolsRequest,
) -> Result<BindToolsResult, String> {
    state
        .local_models
        .bind_tools(state.inner(), request)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn local_models_test_service(
    state: State<'_, AppState>,
    source_id: String,
) -> Result<LocalServiceTestResult, String> {
    state
        .local_models
        .test_service(state.inner(), &source_id)
        .await
        .map_err(|e| e.to_string())
}
