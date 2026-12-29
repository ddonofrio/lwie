//! The helper with fans of the test in place of real ones.

use lwie_fan::{open, serve, Fans, Keeper, Moment, Reading, Result};
use serde_json::Value;
use std::io::{BufRead, BufReader};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const MOST: f64 = 4900.;

/// What a fake fan refuses.
const NOTHING: usize = 0;
/// All of the hold of any fan but the first.
const HOLD: usize = 1;
/// The speed, after it took the mode.
const TARGET: usize = 2;
const FREE: usize = 3;
/// Both writes that a hold needs to end.
const TARGET_AND_FREE: usize = 4;
/// The end of a release, after the speed fell.
const MODE: usize = 5;
/// Nothing, but the new speed shows only after some readings, as on a Mac.
const LATE: usize = 6;

#[derive(Clone)]
struct Fake(Arc<Mutex<Vec<Reading>>>, Arc<AtomicUsize>);

impl Fake {
    fn new(count: usize) -> Self {
        let fan = Reading {
            manual: false,
            target: 1000.,
            most: MOST,
        };
        Self(Arc::new(Mutex::new(vec![fan; count])), Arc::default())
    }
    fn set(&self, fan: usize, manual: bool, target: f64) {
        let mut fans = self.0.lock().unwrap();
        (fans[fan].manual, fans[fan].target) = (manual, target);
    }
    fn fan(&self, fan: usize) -> (bool, f64) {
        let own = self.0.lock().unwrap()[fan];
        (own.manual, own.target)
    }
    fn refuse(&self, refuses: usize) {
        self.1.store(refuses, Ordering::Relaxed);
    }
}

impl Fans for Fake {
    fn count(&self) -> usize {
        self.0.lock().unwrap().len()
    }
    fn read(&mut self, fan: usize) -> Result<Reading> {
        if self.fan(fan).0 && self.1.load(Ordering::Relaxed) >= LATE {
            let readings = self.1.fetch_add(1, Ordering::Relaxed) - LATE;
            if readings == 5 {
                self.set(fan, true, MOST);
                self.refuse(NOTHING);
            }
        }
        Ok(self.0.lock().unwrap()[fan])
    }
    fn hold(&mut self, fan: usize, most: f64) -> Result<()> {
        match self.1.load(Ordering::Relaxed) {
            HOLD if fan > 0 => return Err("refused".into()),
            LATE => self.set(fan, true, 1000.),
            TARGET | TARGET_AND_FREE => {
                self.set(fan, true, 1000.);
                return Err("refused".into());
            }
            _ => self.set(fan, true, most),
        }
        Ok(())
    }
    fn free(&mut self, fan: usize) -> Result<()> {
        if [FREE, TARGET_AND_FREE].contains(&self.1.load(Ordering::Relaxed)) {
            return Err("refused".into());
        }
        let manual = self.1.load(Ordering::Relaxed) == MODE;
        self.set(fan, manual, 1000.);
        Ok(())
    }
}

/// A folder of the test, which goes with it.
struct Folder(PathBuf);

impl Folder {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let number = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("lwie-fan-{}-{number}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    fn marker(&self) -> PathBuf {
        self.0.join("held")
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn wanted() -> Moment {
    Moment {
        holders: 1,
        ..Moment::default()
    }
}

#[test]
fn the_fans_are_held_for_a_holder_and_given_back() {
    let (fans, folder) = (Fake::new(2), Folder::new());
    let mut keeper = Keeper::new(fans.clone(), folder.marker());
    assert!(!keeper.check(Moment::default()));
    assert!(keeper.check(wanted()));
    assert_eq!((fans.fan(0), fans.fan(1)), ((true, MOST), (true, MOST)));
    assert_eq!(keeper.state()["rpm"], MOST);
    assert!(folder.marker().exists());
    // More holders and fewer change nothing, and the last one gives the fans back.
    assert!(
        !keeper.check(Moment {
            holders: 3,
            ..wanted()
        }) && !keeper.check(wanted())
    );
    assert!(keeper.check(Moment::default()));
    assert_eq!((fans.fan(0).0, fans.fan(1).0), (false, false));
    assert!(!folder.marker().exists());
}

#[test]
fn a_newer_choice_of_another_program_stays() {
    let (fans, folder) = (Fake::new(2), Folder::new());
    let mut keeper = Keeper::new(fans.clone(), folder.marker());
    keeper.check(wanted());
    fans.set(0, true, 2500.);
    assert!(keeper.check(wanted()));
    assert_eq!(keeper.state()["reason"], "Another program sets the fan");
    assert_eq!((fans.fan(0), fans.fan(1).0), ((true, 2500.), false));
    assert!(!keeper.check(wanted()));
    keeper.check(Moment::default());
    assert_eq!(fans.fan(0), (true, 2500.));
    // It also stays if it was there before.
    assert!(keeper.check(wanted()));
    assert_eq!((fans.fan(0), fans.fan(1).0), ((true, 2500.), false));
}

#[test]
fn a_battery_gets_no_hold_and_a_sleep_a_new_one() {
    let (fans, folder) = (Fake::new(1), Folder::new());
    let mut keeper = Keeper::new(fans.clone(), folder.marker());
    let battery = Moment {
        on_battery: true,
        ..wanted()
    };
    keeper.check(battery);
    assert!(!fans.fan(0).0);
    keeper.check(wanted());
    assert!(fans.fan(0).0);
    keeper.check(battery);
    assert!(!fans.fan(0).0 && keeper.state()["reason"].is_string());
    keeper.check(wanted());
    fans.set(0, false, 1000.);
    assert!(!keeper.check(Moment {
        slept: true,
        ..wanted()
    }));
    assert_eq!(fans.fan(0), (true, MOST));
}

#[test]
fn a_fan_that_refuses_leaves_all_of_them_automatic() {
    let (fans, folder) = (Fake::new(2), Folder::new());
    fans.refuse(HOLD);
    let mut keeper = Keeper::new(fans.clone(), folder.marker());
    assert!(keeper.check(wanted()));
    assert_eq!(keeper.state()["reason"], "refused");
    assert_eq!((fans.fan(0).0, folder.marker().exists()), (false, false));
    let mut keeper = Keeper::new(Fake::new(0), folder.marker());
    keeper.check(wanted());
    assert_eq!(keeper.state()["state"], "free");
}

#[test]
fn a_new_helper_gives_back_what_a_dead_one_held() {
    let (fans, folder) = (Fake::new(1), Folder::new());
    let mut dead = Keeper::new(fans.clone(), folder.marker());
    dead.check(wanted());
    std::mem::forget(dead);
    Keeper::new(fans.clone(), folder.marker());
    assert_eq!((fans.fan(0).0, folder.marker().exists()), (false, false));
    // Without the file the maximum is the choice of someone else.
    fans.set(0, true, MOST);
    Keeper::new(fans.clone(), folder.marker());
    assert!(fans.fan(0).0);
}

#[test]
fn a_hold_that_stops_half_way_leaves_nothing_behind() {
    let (fans, folder) = (Fake::new(1), Folder::new());
    fans.refuse(TARGET);
    let mut keeper = Keeper::new(fans.clone(), folder.marker());
    keeper.check(wanted());
    assert_eq!((fans.fan(0).0, folder.marker().exists()), (false, false));
    // The same when the helper dies between the two writes.
    std::fs::write(folder.marker(), "taking").unwrap();
    fans.set(0, true, 1000.);
    Keeper::new(fans.clone(), folder.marker());
    assert_eq!((fans.fan(0).0, folder.marker().exists()), (false, false));
    // It tries again later.
    fans.refuse(NOTHING);
    let checks = (0..100)
        .take_while(|_| !fans.fan(0).0)
        .map(|_| keeper.check(wanted()));
    assert!((2..40).contains(&checks.count()));
}

#[test]
fn a_release_that_fails_is_tried_again() {
    let (fans, folder) = (Fake::new(1), Folder::new());
    let mut keeper = Keeper::new(fans.clone(), folder.marker());
    keeper.check(wanted());
    fans.refuse(FREE);
    assert!(keeper.check(Moment::default()));
    assert!(fans.fan(0).0 && !keeper.is_settled() && keeper.state()["reason"].is_string());
    fans.refuse(NOTHING);
    assert!(keeper.check(Moment::default()));
    assert!(!fans.fan(0).0 && keeper.is_settled() && !folder.marker().exists());
}

#[test]
fn a_rest_of_a_hold_goes_back_while_a_client_waits() {
    // The hold stopped half way, at a low speed.
    let (fans, folder) = (Fake::new(1), Folder::new());
    let mut keeper = Keeper::new(fans.clone(), folder.marker());
    fans.refuse(TARGET_AND_FREE);
    keeper.check(wanted());
    assert_eq!(fans.fan(0), (true, 1000.));
    fans.refuse(NOTHING);
    keeper.check(wanted());
    assert!(!fans.fan(0).0 && keeper.is_settled());
    // Another program took the first fan, and the second one stays at the maximum.
    let (fans, folder) = (Fake::new(2), Folder::new());
    let mut keeper = Keeper::new(fans.clone(), folder.marker());
    keeper.check(wanted());
    fans.set(0, true, 2000.);
    fans.refuse(FREE);
    keeper.check(wanted());
    keeper.check(wanted());
    assert!(
        fans.fan(1).0
            && keeper.state()["reason"]
                .as_str()
                .unwrap()
                .contains("go back")
    );
    fans.refuse(NOTHING);
    keeper.check(wanted());
    assert_eq!((fans.fan(0), fans.fan(1).0), ((true, 2000.), false));
}

#[test]
fn a_speed_that_shows_late_is_a_hold() {
    let (fans, folder) = (Fake::new(1), Folder::new());
    let mut keeper = Keeper::new(fans.clone(), folder.marker());
    fans.refuse(LATE);
    keeper.check(wanted());
    assert_eq!(
        (fans.fan(0), keeper.state()["state"].as_str()),
        ((true, MOST), Some("held"))
    );
}

#[test]
fn a_release_that_only_lowers_the_speed_is_not_the_end() {
    let (fans, folder) = (Fake::new(1), Folder::new());
    let mut keeper = Keeper::new(fans.clone(), folder.marker());
    keeper.check(wanted());
    fans.refuse(MODE);
    keeper.check(Moment::default());
    keeper.check(Moment::default());
    assert!(fans.fan(0) == (true, 1000.) && !keeper.is_settled());
    fans.refuse(NOTHING);
    keeper.check(Moment::default());
    assert!(!fans.fan(0).0 && keeper.is_settled());
}

#[test]
fn a_helper_that_sees_no_fan_keeps_the_mark() {
    let folder = Folder::new();
    std::fs::write(folder.marker(), "holding").unwrap();
    assert!(!Keeper::new(Fake::new(0), folder.marker()).is_settled());
    assert!(folder.marker().exists());
}

#[test]
fn a_fan_that_macos_takes_back_is_held_again_a_few_times() {
    let (fans, folder) = (Fake::new(1), Folder::new());
    let mut keeper = Keeper::new(fans.clone(), folder.marker());
    keeper.check(wanted());
    let mut again = 0;
    while fans.fan(0).0 {
        fans.set(0, false, 1000.);
        keeper.check(wanted());
        again += 1;
    }
    assert_eq!((again, keeper.is_settled()), (6, true));
    assert_eq!(keeper.state()["reason"], "macOS takes the fan back");
    let checks = (0..100).take_while(|_| !fans.fan(0).0);
    assert_eq!(checks.map(|_| keeper.check(wanted())).count(), 30);
}

fn until(what: &str, mut done: impl FnMut() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(start.elapsed() < Duration::from_secs(5), "{what}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn line(client: &UnixStream) -> Value {
    client
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let mut line = String::new();
    BufReader::new(client).read_line(&mut line).unwrap();
    serde_json::from_str(&line).unwrap()
}

#[test]
fn a_connection_holds_the_fan_until_it_closes() {
    let (fans, folder, stop) = (Fake::new(1), Folder::new(), AtomicBool::new(false));
    let (path, admits) = (folder.0.join("socket"), AtomicBool::new(true));
    // SAFETY: getuid only reads.
    let listener = open(&path, unsafe { libc::getuid() }).unwrap();
    std::thread::scope(|scope| {
        let (fans, folder, admits, stop) = (&fans, &folder, &admits, &stop);
        // The listener closes with the helper, so no client waits for one that ended.
        scope.spawn(move || {
            let admit = |_: &_| match admits.load(Ordering::Relaxed) {
                true => Ok(()),
                false => Err("not this program".into()),
            };
            let mut keeper = Keeper::new(fans.clone(), folder.marker());
            serve(&listener, &mut keeper, admit, Moment::default, |_| (), stop);
        });
        let first = UnixStream::connect(&path).unwrap();
        assert_eq!(line(&first)["state"], "held");
        let second = UnixStream::connect(&path).unwrap();
        assert_eq!(line(&second)["state"], "held");
        drop(first);
        std::thread::sleep(Duration::from_millis(50));
        assert!(fans.fan(0).0);
        drop(second);
        until("the last client left", || !fans.fan(0).0);
        admits.store(false, Ordering::Relaxed);
        let other = UnixStream::connect(&path).unwrap();
        assert_eq!(line(&other)["reason"], "not this program");
        assert!(!fans.fan(0).0);
        admits.store(true, Ordering::Relaxed);
        let last = UnixStream::connect(&path).unwrap();
        assert_eq!(line(&last)["state"], "held");
        // Many clients do not delay the end of a hold.
        let calm = AtomicBool::new(false);
        std::thread::scope(|crowd| {
            for _ in 0..4 {
                crowd.spawn(|| {
                    while !calm.load(Ordering::Relaxed) {
                        let _ = UnixStream::connect(&path);
                    }
                });
            }
            stop.store(true, Ordering::Relaxed);
            until("the helper ended", || !fans.fan(0).0);
            calm.store(true, Ordering::Relaxed);
        });
    });
    assert!(!folder.marker().exists());
}
