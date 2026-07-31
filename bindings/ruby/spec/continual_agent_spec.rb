# frozen_string_literal: true

require "spec_helper"

# Smoke specs for the ContinualAgent + BotConfig binding surface on the Ruby
# binding. These prove the new classes LOAD against the freshly rebuilt
# +libblazen_cabi.so+ and that config marshalling + method presence work at
# runtime.
#
# A real agentic turn (+#send+ / +#emit_event+ driving the LLM loop) needs a
# live model + API key, so that path is gated on +OPENROUTER_API_KEY+ and
# skipped otherwise. Class load + BotConfig construction / +to_native_scalars+
# marshalling + method presence run unconditionally. The native +.start+ build
# (which wires the live workflow without calling the model) runs whenever the
# cabi exposes the continual-agent + a no-network LLM provider factory.
RSpec.describe "Blazen::ContinualAgent + Blazen::BotConfig" do
  before(:all) { Blazen.init }

  describe "class loading" do
    it "defines Blazen::ContinualAgent" do
      expect(defined?(Blazen::ContinualAgent)).to eq("constant")
      expect(Blazen::ContinualAgent).to be_a(Class)
    end

    it "defines Blazen::BotConfig" do
      expect(defined?(Blazen::BotConfig)).to eq("constant")
      expect(Blazen::BotConfig).to be_a(Class)
    end

    it "exposes the documented instance methods on ContinualAgent" do
      %i[send say message emit_event responses snapshot shutdown].each do |m|
        expect(Blazen::ContinualAgent.instance_methods).to include(m),
                                                            "missing ##{m}"
      end
    end

    it "exposes the documented class builders on ContinualAgent" do
      expect(Blazen::ContinualAgent).to respond_to(:start)
      expect(Blazen::ContinualAgent).to respond_to(:resume)
    end
  end

  describe Blazen::BotConfig do
    it "constructs with defaults (all keyword args optional)" do
      cfg = described_class.new
      expect(cfg.max_iterations).to eq(10)
      expect(cfg.history_tokens).to eq(8192)
      expect(cfg.system_prompt).to be_nil
      expect(cfg.idle_timeout_ms).to be_nil
      expect(cfg.cost_budget_usd).to be_nil
      expect(cfg.summarize).to be(false)
      expect(cfg.time).to eq(enabled: true, timezone: "UTC", fixed_epoch_ms: nil)
      expect(cfg.tick).to eq(interval_ms: nil, cron: nil, use_time_timezone: false)
      expect(cfg.subscriptions).to eq([])
      expect(cfg.stream_agent_events).to be(false)
    end

    it "constructs with every field incl. nested time/tick + subscriptions" do
      cfg = described_class.new(
        system_prompt: "You are a helpful continual agent.",
        max_iterations: 5,
        history_tokens: 4096,
        idle_timeout_ms: 60_000,
        cost_budget_usd: 1.5,
        summarize: true,
        time: { enabled: true, timezone: "America/New_York", fixed_epoch_ms: 1_700_000_000_000 },
        tick: { interval_ms: 30_000, cron: "*/5 * * * *", use_time_timezone: true },
        subscriptions: ["blazen::InboundMessage", "blazen::TickEvent", "custom::Ping"],
        stream_agent_events: true,
      )

      expect(cfg.system_prompt).to eq("You are a helpful continual agent.")
      expect(cfg.max_iterations).to eq(5)
      expect(cfg.history_tokens).to eq(4096)
      expect(cfg.idle_timeout_ms).to eq(60_000)
      expect(cfg.cost_budget_usd).to eq(1.5)
      expect(cfg.summarize).to be(true)
      expect(cfg.time[:timezone]).to eq("America/New_York")
      expect(cfg.tick[:cron]).to eq("*/5 * * * *")
      expect(cfg.subscriptions).to eq(["blazen::InboundMessage", "blazen::TickEvent", "custom::Ping"])
      expect(cfg.stream_agent_events).to be(true)
    end

    describe "#to_native_scalars" do
      it "marshals a fully-populated config with the correct values" do
        cfg = described_class.new(
          system_prompt: "Hi",
          max_iterations: 5,
          history_tokens: 4096,
          idle_timeout_ms: 60_000,
          cost_budget_usd: 1.5,
          summarize: true,
          time: { enabled: true, timezone: "America/New_York", fixed_epoch_ms: 1_700_000_000_000 },
          tick: { interval_ms: 30_000, cron: "*/5 * * * *", use_time_timezone: true },
          stream_agent_events: true,
        )
        s = cfg.to_native_scalars

        expect(s[:max_iterations]).to eq(5)
        expect(s[:history_tokens]).to eq(4096)
        expect(s[:idle_timeout_ms]).to eq(60_000)
        expect(s[:cost_budget_usd]).to eq(1.5)
        expect(s[:summarize]).to be(true)
        expect(s[:time_enabled]).to be(true)
        expect(s[:time_timezone]).to eq("America/New_York")
        expect(s[:time_fixed_epoch_ms]).to eq(1_700_000_000_000)
        expect(s[:tick_interval_ms]).to eq(30_000)
        expect(s[:tick_cron]).to eq("*/5 * * * *")
        expect(s[:tick_use_time_timezone]).to be(true)
        expect(s[:stream_agent_events]).to be(true)
      end

      it "applies the cabi sentinels for the 'none' optionals" do
        s = described_class.new.to_native_scalars

        # idle_timeout / tick interval: -1 means none.
        expect(s[:idle_timeout_ms]).to eq(-1)
        expect(s[:tick_interval_ms]).to eq(-1)
        # cost budget: -1.0 means none.
        expect(s[:cost_budget_usd]).to eq(-1.0)
        # fixed epoch: i64::MIN means "live clock".
        expect(s[:time_fixed_epoch_ms]).to eq(Blazen::FFI::CONTINUAL_AGENT_NO_FIXED_EPOCH)
        # defaults that flow through unchanged.
        expect(s[:max_iterations]).to eq(10)
        expect(s[:history_tokens]).to eq(8192)
        expect(s[:time_enabled]).to be(true)
        expect(s[:time_timezone]).to eq("UTC")
      end
    end

    describe "#native_subscriptions" do
      it "stringifies the subscription list" do
        cfg = described_class.new(subscriptions: ["blazen::InboundMessage", :"custom::Ping"])
        expect(cfg.native_subscriptions).to eq(["blazen::InboundMessage", "custom::Ping"])
      end

      it "returns an empty array when no subscriptions are set" do
        expect(described_class.new.native_subscriptions).to eq([])
      end
    end
  end

  # ------------------------------------------------------------------
  # Native build path: prove ContinualAgent.start wires the live workflow
  # against the rebuilt cabi (no model call — build only). Requires both the
  # continual-agent cabi surface and a no-network LLM provider factory.
  # ------------------------------------------------------------------
  describe ".start (native build, no model call)" do
    have_cabi = Blazen::FFI.respond_to?(:blazen_continual_agent_build_blocking) &&
                Blazen::FFI.respond_to?(:blazen_openai_provider_new)

    if have_cabi
      it "builds a live agent from an OpenAiProvider + InboundMessage subscription" do
        provider = Blazen::OpenAiProvider.new(api_key: "sk-test")
        expect(provider).to be_a(Blazen::LlmProvider)

        config = Blazen::BotConfig.new(
          system_prompt: "Be concise.",
          subscriptions: ["blazen::InboundMessage"],
        )

        agent = Blazen::ContinualAgent.start(
          provider: provider,
          config: config,
          tool_handler: ->(_name, _args) { {} },
          context_provider: ->(_event_json) { "" },
          tools: [],
        )

        expect(agent).to be_a(Blazen::ContinualAgent)
        expect(agent.ptr).not_to be_null

        # snapshot() serializes persisted state with no model call — safe.
        snap = agent.snapshot
        expect(snap).to be_a(String)
        expect(snap).not_to be_empty

        agent.shutdown
      end

      # Regression guard for a bug this smoke test found: building a
      # ContinualAgent WITHOUT a context_provider used to raise a TypeError
      # because ContinualAgent.construct assigned ::FFI::Pointer::NULL to the
      # callback-typed :drop_user_data / :provide fields of
      # BlazenContextProviderVTable (rejected by ffi >= 1.17). The construct
      # path now leaves those fields at their zeroed default, so the null-
      # omitted form builds cleanly.
      it "builds without a context_provider (null-omitted vtable form)" do
        provider = Blazen::OpenAiProvider.new(api_key: "sk-test")
        config = Blazen::BotConfig.new(subscriptions: ["blazen::InboundMessage"])
        agent = Blazen::ContinualAgent.start(
          provider: provider, config: config, tool_handler: ->(_n, _a) { {} }
        )
        expect(agent).to be_a(Blazen::ContinualAgent)
        expect(agent.ptr).not_to be_null
        agent.shutdown
      end

      it "rejects a config that is not a BotConfig" do
        provider = Blazen::OpenAiProvider.new(api_key: "sk-test")
        expect do
          Blazen::ContinualAgent.start(
            provider: provider,
            config: { not: "a botconfig" },
            tool_handler: ->(_n, _a) { {} },
          )
        end.to raise_error(ArgumentError, /must be a Blazen::BotConfig/)
      end
    else
      it "is skipped — continual-agent / provider cabi symbols unavailable" do
        skip "libblazen_cabi missing continual-agent or openai-provider factory"
      end
    end
  end

  # ------------------------------------------------------------------
  # Live agentic turn — needs a real key. Gated + skipped otherwise.
  # ------------------------------------------------------------------
  describe "#send (live turn)", if: ENV["OPENROUTER_API_KEY"] do
    it "drives a real agentic turn" do
      provider = Blazen::OpenRouterProvider.new(api_key: ENV.fetch("OPENROUTER_API_KEY"))
      config = Blazen::BotConfig.new(
        system_prompt: "Reply with a single word.",
        max_iterations: 1,
        subscriptions: ["blazen::InboundMessage"],
      )
      agent = Blazen::ContinualAgent.start(
        provider: provider, config: config, tool_handler: ->(_n, _a) { {} }
      )
      replies = agent.responses
      agent.send("Say hi.")
      first = nil
      Timeout.timeout(20) { first = replies.first }
      agent.shutdown
      expect(first).not_to be_nil
    end
  end
end
