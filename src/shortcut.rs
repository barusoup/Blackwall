//! Start Menu shortcut self-heal (Windows).
//!
//! The installer creates the Start Menu shortcut, but installs that came
//! from the portable exe, the old custom setup, or the silent auto-updater
//! can end up with no shortcut at all, which makes the app undiscoverable
//! in Windows search. So on launch, when the app detects it is running
//! from the installed layout (`%LOCALAPPDATA%\Programs\Blackwall\`), it
//! recreates the shortcut if it is missing. Best effort and silent:
//! any failure is ignored. Portable runs from other folders are left alone.

#[cfg(windows)]
pub fn ensure_installed_shortcut() {
    let Ok(exe) = std::env::current_exe() else {
        return;
    };
    if !is_installed_layout(&exe) {
        return;
    }
    let Ok(appdata) = std::env::var("APPDATA") else {
        return;
    };
    let lnk = std::path::PathBuf::from(appdata)
        .join("Microsoft")
        .join("Windows")
        .join("Start Menu")
        .join("Programs")
        .join("Blackwall")
        .join("Blackwall.lnk");
    if lnk.is_file() {
        return;
    }
    if let Some(parent) = lnk.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = create_shortcut(&exe, &lnk);
}

#[cfg(not(windows))]
pub fn ensure_installed_shortcut() {}

/// True when `exe` is `%LOCALAPPDATA%\Programs\Blackwall\blackwall.exe`.
#[cfg(windows)]
fn is_installed_layout(exe: &std::path::Path) -> bool {
    let Some(parent) = exe.parent() else {
        return false;
    };
    let name_is = |p: &std::path::Path, want: &str| {
        p.file_name()
            .map(|n| n.to_string_lossy().eq_ignore_ascii_case(want))
            .unwrap_or(false)
    };
    if !name_is(parent, "Blackwall") {
        return false;
    }
    let Some(programs) = parent.parent() else {
        return false;
    };
    if !name_is(programs, "Programs") {
        return false;
    }
    let Some(local_root) = programs.parent() else {
        return false;
    };
    let Ok(localappdata) = std::env::var("LOCALAPPDATA") else {
        return false;
    };
    local_root
        .to_string_lossy()
        .eq_ignore_ascii_case(localappdata.trim_end_matches(['\\', '/']))
}

/// Create a `.lnk` file at `lnk` pointing to `exe` via COM IShellLink.
/// Silent best effort: returns false on any failure.
#[cfg(windows)]
fn create_shortcut(exe: &std::path::Path, lnk: &std::path::Path) -> bool {
    use std::ffi::{c_void, OsStr};
    use std::os::windows::ffi::OsStrExt;

    #[repr(C)]
    struct Guid {
        a: u32,
        b: u16,
        c: u16,
        d: [u8; 8],
    }
    const CLSID_SHELL_LINK: Guid = Guid {
        a: 0x0002_1401,
        b: 0x0000,
        c: 0x0000,
        d: [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
    };
    const IID_ISHELL_LINK_W: Guid = Guid {
        a: 0x0002_14F9,
        b: 0x0000,
        c: 0x0000,
        d: [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
    };
    const IID_IPERSIST_FILE: Guid = Guid {
        a: 0x0000_010B,
        b: 0x0000,
        c: 0x0000,
        d: [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
    };
    const CLSCTX_INPROC_SERVER: u32 = 1;
    const COINIT_APARTMENTTHREADED: u32 = 2;

    type IUnknownRelease = unsafe extern "system" fn(*mut c_void) -> u32;
    type QueryInterface =
        unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;
    type SetPathFn = unsafe extern "system" fn(*mut c_void, *const u16) -> i32;
    type SetIconLocationFn = unsafe extern "system" fn(*mut c_void, *const u16, i32) -> i32;
    type SaveFn = unsafe extern "system" fn(*mut c_void, *const u16, i32) -> i32;

    #[link(name = "ole32")]
    unsafe extern "system" {
        fn CoInitializeEx(reserved: *mut c_void, coinit: u32) -> i32;
        fn CoUninitialize();
        fn CoCreateInstance(
            clsid: *const Guid,
            outer: *mut c_void,
            ctx: u32,
            iid: *const Guid,
            obj: *mut *mut c_void,
        ) -> i32;
    }

    unsafe fn vfn<T>(obj: *mut c_void, index: usize) -> T { unsafe {
        let vtable = *(obj as *const *const *const c_void);
        std::mem::transmute_copy(&*vtable.add(index))
    }}
    unsafe fn release(obj: *mut c_void) { unsafe {
        if !obj.is_null() {
            let f: IUnknownRelease = vfn(obj, 2);
            f(obj);
        }
    }}
    fn wide(p: &std::path::Path) -> Vec<u16> {
        p.as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect::<Vec<u16>>()
    }
    fn wide_str(s: &OsStr) -> Vec<u16> {
        s.encode_wide().chain(std::iter::once(0)).collect::<Vec<u16>>()
    }

    unsafe {
        // S_OK (0), S_FALSE (1, already initialized), and RPC_E_CHANGED_MODE
        // (already initialized with another model) are all fine to proceed,
        // but only uninitialize when this call actually initialized COM.
        let init_hr = CoInitializeEx(std::ptr::null_mut(), COINIT_APARTMENTTHREADED);
        let we_initialized = init_hr == 0;
        let mut ok = false;
        let mut link_obj: *mut c_void = std::ptr::null_mut();
        if CoCreateInstance(
            &CLSID_SHELL_LINK,
            std::ptr::null_mut(),
            CLSCTX_INPROC_SERVER,
            &IID_ISHELL_LINK_W,
            &mut link_obj,
        ) >= 0
            && !link_obj.is_null()
        {
            let exe_w = wide(exe);
            let work_w = wide_str(exe.parent().map(|p| p.as_os_str()).unwrap_or(OsStr::new("")));
            let set_path: SetPathFn = vfn(link_obj, 20);
            let set_workdir: SetPathFn = vfn(link_obj, 9);
            let set_icon: SetIconLocationFn = vfn(link_obj, 17);
            set_path(link_obj, exe_w.as_ptr());
            set_workdir(link_obj, work_w.as_ptr());
            set_icon(link_obj, exe_w.as_ptr(), 0);

            let mut persist: *mut c_void = std::ptr::null_mut();
            let qi: QueryInterface = vfn(link_obj, 0);
            if qi(link_obj, &IID_IPERSIST_FILE, &mut persist) >= 0 && !persist.is_null() {
                let lnk_w = wide(lnk);
                let save: SaveFn = vfn(persist, 6);
                ok = save(persist, lnk_w.as_ptr(), 1) >= 0;
                release(persist);
            }
            release(link_obj);
        }
        if we_initialized {
            CoUninitialize();
        }
        ok && lnk.is_file()
    }
}

#[cfg(all(windows, test))]
mod tests {
    use super::*;

    #[test]
    fn create_shortcut_writes_a_lnk_file() {
        let dir = std::env::temp_dir().join(format!(
            "bw_lnk_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let exe = dir.join("blackwall.exe");
        std::fs::write(&exe, b"dummy").unwrap();
        let lnk = dir.join("Programs").join("Blackwall").join("Blackwall.lnk");
        std::fs::create_dir_all(lnk.parent().unwrap()).unwrap();
        assert!(create_shortcut(&exe, &lnk));
        let meta = std::fs::metadata(&lnk).unwrap();
        assert!(meta.len() > 100, "lnk too small: {}", meta.len());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
