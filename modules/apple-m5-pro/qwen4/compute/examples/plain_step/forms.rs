use lwie_qwen4_metal::engine::{Form, Held};

/// The forms in which a dispatch starts on what the one before it has finished, or
/// which leave out a wait in another way. An arm that starts with `held` keeps the
/// barrier, and after `unread` the second dispatch is also the usual one.
pub fn tails(one: Form) -> Vec<(&'static str, Form)> {
    let same = Form { early_state: true, early_inputs: true, early_output: true, early_route: true, settle_beside: true, ..one };
    let route = Form { early_route: true, ..one };
    let inputs = Form { early_inputs: true, ..one };
    let output = Form { early_output: true, ..one };
    let state = Form { early_state: true, ..one };
    vec![
        ("one", one),
        ("again", one),
        ("early-route", route),
        ("shared-beside", Form { shared_beside: true, ..one }),
        ("joined-gate", Form { joined_gate: true, ..one }),
        ("early-inputs", inputs),
        ("early-output", output),
        ("early-state", state),
        ("held-route", Form { held: Held::Yes, ..route }),
        ("held-inputs", Form { held: Held::Yes, ..inputs }),
        ("held-output", Form { held: Held::Yes, ..output }),
        ("held-state", Form { held: Held::Yes, ..state }),
        ("unread-route", Form { held: Held::Unread, ..route }),
        ("unread-inputs", Form { held: Held::Unread, ..inputs }),
        ("unread-output", Form { held: Held::Unread, ..output }),
        ("unread-state", Form { held: Held::Unread, ..state }),
        ("settle-beside", Form { settle_beside: true, ..one }),
        ("early-mix", Form { early_mix: true, ..one }),
        ("both", Form { early_mix: true, early_state: true, ..one }),
        ("same-bits", same),
        ("all", Form { early_mix: true, ..same }),
    ]
}

/// The first two arms, and those that `--arms` names between commas. All of them without it.
pub fn chosen(arguments: &[String], one: Form) -> Result<Vec<(&'static str, Form)>, String> {
    let all = tails(one);
    let Some(at) = arguments.iter().position(|argument| argument == "--arms") else { return Ok(all) };
    let names: Vec<_> = arguments.get(at + 1).ok_or("--arms needs names")?.split(',').collect();
    if let Some(unknown) = names.iter().find(|&&name| all.iter().all(|arm| arm.0 != name)) {
        return Err(format!("No arm is called {unknown}"));
    }
    Ok(all.into_iter().enumerate().filter(|(index, arm)| *index < 2 || names.contains(&arm.0)).map(|(_, arm)| arm).collect())
}
