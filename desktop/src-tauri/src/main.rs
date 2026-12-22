#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
mod bridge;
fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(bridge::Worker::default())
        .invoke_handler(tauri::generate_handler![bridge::request])
        .run(tauri::generate_context!())
        .expect("Unable to start Locode");
}
