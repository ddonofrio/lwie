use super::*;

#[test]
fn policy_is_explicit_per_action() {
    let mut policy = Auth::default();
    for op in [Access::Models, Access::Inference, Access::Management] {
        assert!(!policy.requires(op));
    }
    policy.enabled = true;
    policy.models = false;
    assert!(!policy.requires(Access::Models));
    assert!(policy.requires(Access::Inference));
    assert!(policy.requires(Access::Management));
    policy.inference = false;
    assert!(!policy.requires(Access::Inference));
    assert!(policy.requires(Access::Management));
}

#[test]
fn validate_before_saving_and_round_trip() {
    let root = std::env::temp_dir().join(format!("lwie-config-test-{}", std::process::id()));
    let home = Home::at(root.clone()).unwrap();
    let mut cfg = home.read().unwrap();
    assert!(cfg.listen.ip().is_loopback());
    cfg.listen = "127.0.0.1:17890".parse().unwrap();
    cfg.auth.enabled = true;
    assert!(cfg.validate(false).is_err());
    cfg.validate(true).unwrap();
    home.save(&cfg).unwrap();
    assert_eq!(home.read().unwrap(), cfg);
    cfg.listen = "0.0.0.0:9020".parse().unwrap();
    assert!(home.save(&cfg).is_err());
    assert_eq!(home.read().unwrap().listen.port(), 17890);
    assert_eq!(
        fs::metadata(root.join("config.json")).unwrap().mode() & 0o777,
        0o600
    );
    assert!(serde_json::from_str::<Config>(r#"{"key":"secret"}"#).is_err());
    assert!(cfg.embeddings.enabled);
    assert_eq!(cfg.embeddings.listen, "127.0.0.1:8081".parse().unwrap());
    cfg.listen = "127.0.0.1:17890".parse().unwrap();
    // The daemon reports a taken address and keeps serving generation.
    cfg.embeddings.listen = cfg.listen;
    cfg.validate(true).unwrap();
    cfg.embeddings.listen = "127.0.0.1:0".parse().unwrap();
    cfg.validate(true).unwrap();
    cfg.embeddings.listen = "0.0.0.0:8081".parse().unwrap();
    assert!(cfg.validate(true).is_err());
    fs::remove_dir_all(root).unwrap();
}
#[test]
fn reject_shared_control_directory() {
    let path = std::env::temp_dir().join(format!("lwie-unsafe-{}", std::process::id()));
    fs::create_dir(&path).unwrap();
    fs::set_permissions(&path, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
    assert!(Home::at(path.clone()).is_err());
    fs::remove_dir(&path).unwrap();
}
