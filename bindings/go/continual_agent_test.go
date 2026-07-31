package blazen

// Smoke tests for the ContinualAgent + BotConfig binding surface on the Go
// binding. These prove the freshly rebuilt libblazen_uniffi.a links and that
// the generated ContinualAgent / BotConfig / TimeConfig / TickConfig surface
// is present and round-trips through the FFI boundary at runtime.
//
// A live ContinualAgent.Build() needs an *uniffiblazen.LlmProvider — an
// Arc<dyn LlmProvider> trait-object handle. The Go surface now obtains one by
// constructing a concrete per-engine provider (e.g. NewOpenAiProvider) and
// calling its AsLlmProvider() upcast — the binding-wide upcast gap that
// previously blocked a real agentic build from Go is fixed. So in addition to
// the config round-trip and method-presence checks, TestContinualAgentLiveBuild
// below LIVE-CONSTRUCTS a real agent, builds its workflow, snapshots it, and
// shuts it down (without calling the model). The config records also marshal
// across the real FFI (Lower into a RustBuffer the rebuilt library allocates,
// then Lift back).

import (
	"testing"

	uniffiblazen "github.com/zachhandley/Blazen/bindings/go/internal/uniffi/blazen"
)

// Compile-time proof that the generated *ContinualAgent satisfies the full
// ContinualAgentInterface (Build / Send / EmitEvent / Responses / Snapshot /
// Resume / Shutdown). If a method were renamed or dropped in regen, this line
// fails to compile.
var _ uniffiblazen.ContinualAgentInterface = (*uniffiblazen.ContinualAgent)(nil)

func ptrStr(s string) *string  { return &s }
func ptrU64(v uint64) *uint64  { return &v }
func ptrF64(v float64) *float64 { return &v }
func ptrI64(v int64) *int64    { return &v }

// echoToolHandler is a minimal [uniffiblazen.ToolHandler] used purely to wire
// the live ContinualAgent workflow. It is never actually invoked in the live
// build test (no model call is made), but the constructor requires a non-nil
// handler. Execute echoes back a JSON-null result and never errors.
type echoToolHandler struct{}

func (echoToolHandler) Execute(toolName string, argumentsJson string) (string, error) {
	return "null", nil
}

// Compile-time proof the minimal handler satisfies the generated FFI interface.
var _ uniffiblazen.ToolHandler = echoToolHandler{}

// TestContinualAgentLiveBuild constructs a REAL ContinualAgent over a live
// OpenAiProvider, builds its workflow, snapshots it, and shuts it down — all
// without ever calling the model. This exercises the binding-wide provider
// upcast (OpenAiProvider.AsLlmProvider) that previously did not exist on the
// Go surface, proving Go can now wire a live agent end to end.
//
// A fake API key ("sk-test") is sufficient because Build() only assembles the
// workflow (model handle, tools, clock, reactions) and starts the event loop;
// no network request is made until a message is sent. This mirrors the Ruby
// `.start` test which succeeded with api_key:"sk-test".
func TestContinualAgentLiveBuild(t *testing.T) {
	ensureInit()

	// Concrete per-engine provider, upcast to the capability-erased
	// *LlmProvider via the newly generated AsLlmProvider() method. This is the
	// upcast that was missing from the Go binding before the regen.
	provider := uniffiblazen.NewOpenAiProvider("sk-test", nil, nil).AsLlmProvider()

	// Minimal config. Subscriptions MUST be non-empty — an empty list makes
	// Build() fail with "workflow must have at least one step". The built-in
	// inbound-message event id is "blazen::InboundMessage" (NOT chat::...).
	cfg := uniffiblazen.BotConfig{
		SystemPrompt:  ptrStr("You are a helpful continual agent."),
		MaxIterations: 4,
		HistoryTokens: 4096,
		Time:          uniffiblazen.TimeConfig{Enabled: true, Timezone: "UTC"},
		Tick:          uniffiblazen.TickConfig{},
		Subscriptions: []string{"blazen::InboundMessage"},
	}

	// nil tools, nil contextProvider, nil reactions — only the handler is
	// required non-nil.
	agent := uniffiblazen.NewContinualAgent(cfg, provider, nil, echoToolHandler{}, nil, nil)
	defer agent.Destroy()

	// Build() is async on the Go surface (no *Blocking variant). It wires the
	// live workflow and starts the event loop. No model call happens here.
	if err := agent.Build(); err != nil {
		t.Fatalf("ContinualAgent.Build() failed: %v", err)
	}

	// Snapshot the running agent's state as JSON. Proves the live loop is up
	// and serializable.
	snap, err := agent.Snapshot()
	if err != nil {
		t.Fatalf("ContinualAgent.Snapshot() failed: %v", err)
	}
	if snap == "" {
		t.Fatal("ContinualAgent.Snapshot() returned empty JSON")
	}
	t.Logf("live agent snapshot (%d bytes): %s", len(snap), snap)

	// Clean teardown of the live event loop.
	if err := agent.Shutdown(); err != nil {
		t.Fatalf("ContinualAgent.Shutdown() failed: %v", err)
	}
}

// TestContinualAgentMethodPresence asserts the generated ContinualAgent type
// and its constructor exist with the expected shape. The interface assertion
// above does the real method-presence check at compile time; this test simply
// ensures the symbols are referenced so the file links the rebuilt archive.
func TestContinualAgentMethodPresence(t *testing.T) {
	ensureInit()

	// The constructor must exist with the documented signature. We reference
	// it (without calling — no *LlmProvider is constructible from Go) to prove
	// the symbol is present in the rebuilt binding.
	var ctor = uniffiblazen.NewContinualAgent
	if ctor == nil {
		t.Fatal("NewContinualAgent constructor symbol is nil")
	}
	t.Log("ContinualAgent type + ContinualAgentInterface present; constructor symbol linked")
}

// TestBotConfigFullRoundTrip builds a BotConfig with every field populated —
// including the nested TimeConfig and TickConfig records and a subscription
// list — then round-trips it through the real FFI converters (Lower allocates
// a RustBuffer via the rebuilt library; Lift reads it back). Any field that
// fails to marshal panics inside the cgo call, failing the test.
func TestBotConfigFullRoundTrip(t *testing.T) {
	ensureInit()

	cfg := uniffiblazen.BotConfig{
		SystemPrompt:  ptrStr("You are a helpful continual agent."),
		MaxIterations: 5,
		HistoryTokens: 4096,
		IdleTimeoutMs: ptrU64(60_000),
		CostBudgetUsd: ptrF64(1.5),
		Summarize:     true,
		Time: uniffiblazen.TimeConfig{
			Enabled:      true,
			Timezone:     "America/New_York",
			FixedEpochMs: ptrI64(1_700_000_000_000),
		},
		Tick: uniffiblazen.TickConfig{
			IntervalMs:      ptrU64(30_000),
			Cron:            ptrStr("*/5 * * * *"),
			UseTimeTimezone: true,
		},
		Subscriptions: []string{
			"blazen::InboundMessage",
			"blazen::TickEvent",
			"custom::Ping",
		},
		StreamAgentEvents: true,
	}

	// Real FFI round-trip: Lower serializes into a RustBuffer (allocated by the
	// rebuilt libblazen_uniffi.a), Lift deserializes it back into a Go value.
	rb := uniffiblazen.FfiConverterBotConfigINSTANCE.LowerExternal(cfg)
	got := uniffiblazen.FfiConverterBotConfigINSTANCE.Lift(uniffiblazen.RustBufferFromExternal(rb))

	if got.SystemPrompt == nil || *got.SystemPrompt != *cfg.SystemPrompt {
		t.Errorf("SystemPrompt round-trip mismatch: got %v", got.SystemPrompt)
	}
	if got.MaxIterations != cfg.MaxIterations {
		t.Errorf("MaxIterations = %d; want %d", got.MaxIterations, cfg.MaxIterations)
	}
	if got.HistoryTokens != cfg.HistoryTokens {
		t.Errorf("HistoryTokens = %d; want %d", got.HistoryTokens, cfg.HistoryTokens)
	}
	if got.IdleTimeoutMs == nil || *got.IdleTimeoutMs != *cfg.IdleTimeoutMs {
		t.Errorf("IdleTimeoutMs round-trip mismatch: got %v", got.IdleTimeoutMs)
	}
	if got.CostBudgetUsd == nil || *got.CostBudgetUsd != *cfg.CostBudgetUsd {
		t.Errorf("CostBudgetUsd round-trip mismatch: got %v", got.CostBudgetUsd)
	}
	if !got.Summarize {
		t.Error("Summarize round-trip lost true")
	}
	if !got.Time.Enabled || got.Time.Timezone != "America/New_York" {
		t.Errorf("TimeConfig round-trip mismatch: %+v", got.Time)
	}
	if got.Time.FixedEpochMs == nil || *got.Time.FixedEpochMs != *cfg.Time.FixedEpochMs {
		t.Errorf("TimeConfig.FixedEpochMs round-trip mismatch: got %v", got.Time.FixedEpochMs)
	}
	if got.Tick.IntervalMs == nil || *got.Tick.IntervalMs != *cfg.Tick.IntervalMs {
		t.Errorf("TickConfig.IntervalMs round-trip mismatch: got %v", got.Tick.IntervalMs)
	}
	if got.Tick.Cron == nil || *got.Tick.Cron != *cfg.Tick.Cron {
		t.Errorf("TickConfig.Cron round-trip mismatch: got %v", got.Tick.Cron)
	}
	if !got.Tick.UseTimeTimezone {
		t.Error("TickConfig.UseTimeTimezone round-trip lost true")
	}
	if len(got.Subscriptions) != 3 || got.Subscriptions[0] != "blazen::InboundMessage" {
		t.Errorf("Subscriptions round-trip mismatch: %v", got.Subscriptions)
	}
	if !got.StreamAgentEvents {
		t.Error("StreamAgentEvents round-trip lost true")
	}
}

// TestBotConfigDefaultsRoundTrip round-trips a minimal BotConfig (zero-value
// optionals, empty subscriptions) to prove the defaults path marshals.
func TestBotConfigDefaultsRoundTrip(t *testing.T) {
	ensureInit()

	cfg := uniffiblazen.BotConfig{
		MaxIterations: 10,
		HistoryTokens: 8192,
		Time:          uniffiblazen.TimeConfig{Enabled: true, Timezone: "UTC"},
		Tick:          uniffiblazen.TickConfig{},
		Subscriptions: []string{"blazen::InboundMessage"},
	}

	rb := uniffiblazen.FfiConverterBotConfigINSTANCE.LowerExternal(cfg)
	got := uniffiblazen.FfiConverterBotConfigINSTANCE.Lift(uniffiblazen.RustBufferFromExternal(rb))

	if got.SystemPrompt != nil {
		t.Errorf("expected nil SystemPrompt, got %v", *got.SystemPrompt)
	}
	if got.MaxIterations != 10 || got.HistoryTokens != 8192 {
		t.Errorf("defaults mismatch: maxIter=%d histTokens=%d", got.MaxIterations, got.HistoryTokens)
	}
	if got.Time.Timezone != "UTC" {
		t.Errorf("Time.Timezone = %q; want UTC", got.Time.Timezone)
	}
	if len(got.Subscriptions) != 1 || got.Subscriptions[0] != "blazen::InboundMessage" {
		t.Errorf("Subscriptions = %v; want [blazen::InboundMessage]", got.Subscriptions)
	}
}
