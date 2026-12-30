fn main() {
    #[cfg(windows)]
    {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/app/blackwall.ico");
        let version = std::env::var("CARGO_PKG_VERSION").unwrap_or_default();
        res.set("CompanyName", "barusoup");
        res.set("ProductName", "Blackwall");
        res.set("FileDescription", "Blackwall Personal AI Assistant");
        res.set("InternalName", "Blackwall");
        res.set("OriginalFilename", "blackwall.exe");
        res.set("LegalCopyright", "Copyright (c) 2026 barusoup");
        res.set("FileVersion", &version);
        res.set("ProductVersion", &version);
        res.set_manifest_file("assets/app/blackwall.manifest");
        if let Err(err) = res.compile() {
            println!("cargo:warning=failed to embed Windows icon: {err}");
        }
        println!("cargo:rerun-if-changed=assets/app/blackwall.ico");
        println!("cargo:rerun-if-changed=assets/app/blackwall.manifest");
        println!("cargo:rerun-if-changed=build.rs");
    }
}
