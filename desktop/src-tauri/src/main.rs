#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
mod bridge;
mod monitor;

use tauri::Manager;

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(bridge::Worker::default())
        .manage(monitor::Monitor::default())
        .invoke_handler(tauri::generate_handler![
            bridge::request,
            monitor::hardware_stats
        ])
        .build(tauri::generate_context!())
        .expect("Unable to start Locode")
        .run(|app_handle, event| {
            if matches!(event, tauri::RunEvent::Exit) {
                let worker = app_handle.state::<bridge::Worker>();
                tauri::async_runtime::block_on(worker.shutdown());
            }
        });
}
