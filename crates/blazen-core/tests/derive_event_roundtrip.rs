//! A4 acceptance test: a downstream-style event declared with the re-exported
//! `#[derive(blazen_core::Event)]` macro must auto-register its deserializer so
//! it round-trips through `blazen_events::try_deserialize_event` to the
//! CONCRETE type (not a `DynamicEvent` fallback).
//!
//! This mirrors what a real external consumer writes: it names only
//! `blazen_core` for the derive and `blazen_events` for the runtime trait /
//! registry, never the (transitively-private) `blazen-macros` crate.

use blazen_events::Event as _;

/// A consumer-defined event using the re-exported derive. The derive emits a
/// `blazen_events::register_event_deserializer(...)` call inside `event_type()`
/// (guarded by `std::sync::Once`), so touching `event_type()` once registers
/// the concrete deserializer process-wide.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, blazen_core::Event)]
struct DownstreamEvent {
    label: String,
    score: i64,
}

#[test]
fn derived_event_roundtrips_to_concrete_type() {
    // event_type() is `concat!(module_path!(), "::", "DownstreamEvent")`.
    let type_id = DownstreamEvent::event_type();
    assert!(
        type_id.ends_with("::DownstreamEvent"),
        "unexpected event_type id: {type_id}"
    );

    let evt = DownstreamEvent {
        label: "alpha".to_owned(),
        score: 7,
    };
    let json = blazen_events::Event::to_json(&evt);

    // The derive must have registered a deserializer, so this reconstructs the
    // CONCRETE type rather than returning None (which callers turn into a
    // DynamicEvent fallback that breaks downcast_ref).
    let revived = blazen_events::try_deserialize_event(type_id, &json)
        .expect("derived event must register a deserializer");

    assert_eq!(revived.event_type_id(), type_id);
    let concrete = revived
        .downcast_ref::<DownstreamEvent>()
        .expect("must downcast to the concrete DownstreamEvent, not DynamicEvent");
    assert_eq!(concrete.label, "alpha");
    assert_eq!(concrete.score, 7);
}
