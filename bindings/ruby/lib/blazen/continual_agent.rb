# frozen_string_literal: true

require "json"

module Blazen
  # Plain-Ruby configuration bundle for a {ContinualAgent}.
  #
  # Holds every scalar/structural knob {ContinualAgent.start} marshals into the
  # flat +blazen_continual_agent_new+ argument list. Construct it with keyword
  # arguments (all optional — the defaults mirror the cabi's +BotConfig+
  # defaults) and hand it to {ContinualAgent.start} / {ContinualAgent.resume}.
  #
  # @example
  #   config = Blazen::BotConfig.new(
  #     system_prompt: "You are a helpful, always-on assistant.",
  #     max_iterations: 8,
  #     history_tokens: 16_384,
  #     idle_timeout_ms: 300_000,
  #     cost_budget_usd: 5.0,
  #     summarize: true,
  #     time: { enabled: true, timezone: "America/New_York" },
  #     tick: { cron: "0 */15 * * * *", use_time_timezone: true },
  #     subscriptions: ["inbox.message", "calendar.reminder"],
  #     stream_agent_events: true,
  #   )
  class BotConfig
    # @return [String, nil] base system prompt (null = none)
    attr_accessor :system_prompt
    # @return [Integer] cap on agentic tool-call rounds per turn
    attr_accessor :max_iterations
    # @return [Integer] conversation-memory token budget
    attr_accessor :history_tokens
    # @return [Integer, nil] shut the loop down after this idle window in ms
    #   (+nil+ disables the idle timeout)
    attr_accessor :idle_timeout_ms
    # @return [Float, nil] abort once accumulated LLM cost exceeds this USD
    #   ceiling (+nil+ disables the budget guard)
    attr_accessor :cost_budget_usd
    # @return [Boolean] compact older history before each turn
    attr_accessor :summarize
    # @return [Hash] time-injection config:
    #   +{ enabled: Boolean, timezone: String, fixed_epoch_ms: Integer|nil }+
    attr_accessor :time
    # @return [Hash] self-wake config:
    #   +{ interval_ms: Integer|nil, cron: String|nil, use_time_timezone: Boolean }+
    attr_accessor :tick
    # @return [Array<String>] event-type identifiers this agent subscribes to
    attr_accessor :subscriptions
    # @return [Boolean] surface intermediate agent-step events on the response
    #   stream during each turn
    attr_accessor :stream_agent_events

    # @param system_prompt [String, nil]
    # @param max_iterations [Integer]
    # @param history_tokens [Integer]
    # @param idle_timeout_ms [Integer, nil]
    # @param cost_budget_usd [Float, nil]
    # @param summarize [Boolean]
    # @param time [Hash] +{ enabled:, timezone:, fixed_epoch_ms: }+
    # @param tick [Hash] +{ interval_ms:, cron:, use_time_timezone: }+
    # @param subscriptions [Array<String>]
    # @param stream_agent_events [Boolean]
    def initialize(system_prompt: nil, max_iterations: 10, history_tokens: 8192,
                   idle_timeout_ms: nil, cost_budget_usd: nil, summarize: false,
                   time: {}, tick: {}, subscriptions: [], stream_agent_events: false)
      @system_prompt       = system_prompt
      @max_iterations      = max_iterations
      @history_tokens      = history_tokens
      @idle_timeout_ms     = idle_timeout_ms
      @cost_budget_usd     = cost_budget_usd
      @summarize           = summarize
      @time                = { enabled: true, timezone: "UTC", fixed_epoch_ms: nil }.merge(time || {})
      @tick                = { interval_ms: nil, cron: nil, use_time_timezone: false }.merge(tick || {})
      @subscriptions       = Array(subscriptions)
      @stream_agent_events = stream_agent_events
    end

    # @api private
    # Marshals this config into the scalar slice of +blazen_continual_agent_new+
    # arguments, applying the cabi sentinels for "none":
    #
    # * +idle_timeout_ms+ / +tick.interval_ms+ — negative (+-1+) means none.
    # * +cost_budget_usd+ — negative (+-1.0+) means none.
    # * +time.fixed_epoch_ms+ — +i64::MIN+
    #   ({Blazen::FFI::CONTINUAL_AGENT_NO_FIXED_EPOCH}) means "live clock".
    #
    # @return [Hash] keyword-shaped scalars consumed by {ContinualAgent.start}.
    def to_native_scalars
      time     = @time || {}
      tick     = @tick || {}
      epoch_ms = time[:fixed_epoch_ms]
      {
        max_iterations:         (@max_iterations || 10).to_i,
        history_tokens:         (@history_tokens || 8192).to_i,
        idle_timeout_ms:        @idle_timeout_ms.nil? ? -1 : @idle_timeout_ms.to_i,
        cost_budget_usd:        @cost_budget_usd.nil? ? -1.0 : @cost_budget_usd.to_f,
        summarize:              @summarize ? true : false,
        time_enabled:           time.fetch(:enabled, true) ? true : false,
        time_timezone:          time[:timezone],
        time_fixed_epoch_ms:    epoch_ms.nil? ? Blazen::FFI::CONTINUAL_AGENT_NO_FIXED_EPOCH : epoch_ms.to_i,
        tick_interval_ms:       tick[:interval_ms].nil? ? -1 : tick[:interval_ms].to_i,
        tick_cron:              tick[:cron],
        tick_use_time_timezone: tick.fetch(:use_time_timezone, false) ? true : false,
        stream_agent_events:    @stream_agent_events ? true : false,
      }
    end

    # @api private
    # @return [String, nil] the system prompt (null = none)
    def native_system_prompt
      @system_prompt
    end

    # @api private
    # @return [Array<String>] the subscription event-type strings
    def native_subscriptions
      Array(@subscriptions).map(&:to_s)
    end
  end

  # Per-turn context-provider callback registry for {ContinualAgent}.
  #
  # Same indirection rationale as the tool-handler / sink registries: the C ABI
  # hands back an opaque +user_data+ pointer, and we can't stuff a GC-tracked
  # Ruby +Proc+ into it, so we key a module-level hash by a monotonic integer ID
  # and cast that ID to +void*+. The registry holds a strong reference until
  # +drop_user_data+ fires (when the wrapping +CContextProvider+ drops on the
  # Rust side).
  module ContextProviders
    @registry = {}
    @registry_mutex = Mutex.new
    @next_id = 0

    # @api private
    # @return [Integer] new registry ID
    def self.register(callable)
      @registry_mutex.synchronize do
        @next_id += 1
        id = @next_id
        @registry[id] = callable
        id
      end
    end

    # @api private
    def self.unregister(id)
      @registry_mutex.synchronize { @registry.delete(id) }
    end

    # @api private
    # @return [#call, nil]
    def self.lookup(id)
      @registry_mutex.synchronize { @registry[id] }
    end

    # +provide+ thunk for the +BlazenContextProviderVTable+. Looks up the
    # Ruby-side callable by its registry ID (passed back as +user_data+), hands
    # it the caller-owned +event_json+ C string (which we must NOT free), and
    # returns a heap-allocated NUL-terminated C string the cabi reclaims via
    # +blazen_string_free+ (+CString::from_raw+ — the system allocator; same
    # allocator-compatibility note as the Agent tool-handler trampoline).
    #
    # The callable is invoked with the raw +event_json+ string and must return
    # a String (forwarded verbatim into the turn's system prompt). A +nil+ /
    # empty return injects nothing. On any Ruby exception we log to STDERR and
    # return null (treated as an empty context string).
    PROVIDE_FN = ::FFI::Function.new(
      :pointer,
      %i[pointer pointer],
      proc do |user_data_ptr, event_json_ptr|
        id = user_data_ptr.address
        callable = lookup(id)

        if callable.nil?
          warn "[blazen] context provider not found for id=#{id}"
          next(::FFI::Pointer::NULL)
        end

        begin
          event_json = event_json_ptr.null? ? "" : event_json_ptr.read_string
          result = callable.call(event_json)
          context_str = result.nil? ? "" : result.to_s

          # Hand a NUL-terminated buffer back to Rust. The cabi reclaims it via
          # +CString::from_raw+ (the system allocator), so disable AutoRelease
          # here — otherwise Ruby would free the same buffer on GC and Rust
          # would double-free it.
          ptr = ::FFI::MemoryPointer.from_string(context_str)
          ptr.autorelease = false
          ptr
        rescue StandardError => e
          warn "[blazen] context provider raised: #{e.class}: #{e.message}"
          warn e.backtrace.join("\n") if e.backtrace
          ::FFI::Pointer::NULL
        end
      end,
      blocking: true,
    )

    # +drop_user_data+ thunk: releases the registry slot when the native
    # +CContextProvider+ wrapper drops (when the agent drops on the Rust side).
    DROP_USER_DATA_FN = ::FFI::Function.new(
      :void,
      [:pointer],
      proc do |user_data_ptr|
        unregister(user_data_ptr.address)
      end,
    )
  end

  # An always-on, event-driven agent. Wraps +BlazenContinualAgent *+.
  #
  # Unlike a one-shot {Blazen::Agents::Agent}, a {ContinualAgent} runs a live
  # loop: configure it with a {BotConfig} (system prompt, history/iteration
  # budgets, idle/cost guards, time injection, ticks, and event subscriptions),
  # wire tools (exactly as {Blazen::Agents.new} does), optionally attach a
  # per-turn +context_provider+ and a Hash of event-type +reactions+, then
  # {ContinualAgent.start} (or {ContinualAgent.resume} from a snapshot) the
  # live workflow. Drive it with {#send} / {#emit_event}, consume replies via
  # {#responses}, capture resumable state with {#snapshot}, and tear it down
  # with {#shutdown}.
  #
  # @example Start, drive, and read replies
  #   agent = Blazen::ContinualAgent.start(
  #     provider: Blazen::OpenAiProvider.new(api_key: key),
  #     config: Blazen::BotConfig.new(system_prompt: "Be concise."),
  #     tools: [],
  #     tool_handler: ->(_name, _args) { {} },
  #     context_provider: ->(event_json) { "Now: #{Time.now.utc.iso8601}" },
  #     reactions: { "inbox.message" => ->(event) { Blazen::Workflow::StepOutput.none } },
  #   )
  #   replies = agent.responses
  #   agent.send("Hello!")          # NOTE: real method, shadows Object#send
  #   replies.each { |event| puts event.data_json }
  #
  # @note +ContinualAgent#send+ shadows +Object#send+
  #   Ruby's +Object#send+ (the reflective invoker) is shadowed here by
  #   {#send}, which posts a message into the agent. This matches the
  #   cross-binding consumer name (+send+). For reflective invocation use
  #   +Object#__send__+ (or +public_send+). Aliases {#say} and {#message} are
  #   also provided.
  class ContinualAgent
    # @api private
    # Sentinel queue value pushed by the response sink's +on_close+.
    STREAM_END = :__blazen_continual_agent_stream_end__

    # @api private
    # @param raw_ptr [::FFI::Pointer] caller-owned +BlazenContinualAgent *+
    def initialize(raw_ptr)
      if raw_ptr.nil? || raw_ptr.null?
        raise Blazen::InternalError, "ContinualAgent: native constructor returned null"
      end

      @ptr = ::FFI::AutoPointer.new(raw_ptr, Blazen::FFI.method(:blazen_continual_agent_free))
    end

    # @return [::FFI::AutoPointer] the underlying native handle
    attr_reader :ptr

    # Sends a plain-text message into the agent, driving one agentic turn.
    # Non-blocking: the reply arrives on the {#responses} stream.
    #
    # @note This is a real instance method that SHADOWS +Object#send+. Calling
    #   +agent.send("hi")+ posts a message; use +agent.__send__(:meth, ...)+
    #   for reflective invocation.
    #
    # @param text [String] the user message
    # @return [self]
    def send(text)
      out_err = ::FFI::MemoryPointer.new(:pointer)
      Blazen::FFI.with_cstring(text.to_s) do |t|
        Blazen::FFI.blazen_continual_agent_send(@ptr, t, out_err)
      end
      Blazen::FFI.check_error!(out_err)
      self
    end
    alias say send
    alias message send

    # Emits an arbitrary event into the agent's loop. +event_type+ names the
    # event class (must appear in the configured {BotConfig#subscriptions} to
    # be reacted to) and +payload+ is its JSON-encoded payload.
    #
    # @param event_type [String] the event class identifier
    # @param payload_json [String, Hash, Array, Object] JSON string, or any
    #   +JSON.dump+able value
    # @return [self]
    def emit_event(event_type, payload_json)
      json = payload_json.is_a?(String) ? payload_json : JSON.dump(payload_json)
      out_err = ::FFI::MemoryPointer.new(:pointer)
      Blazen::FFI.with_cstring(event_type.to_s) do |t|
        Blazen::FFI.with_cstring(json) do |p|
          Blazen::FFI.blazen_continual_agent_emit_event(@ptr, t, p, out_err)
        end
      end
      Blazen::FFI.check_error!(out_err)
      self
    end

    # Subscribes to the agent's reply stream and returns a lazy {Enumerator}
    # that yields {Blazen::Workflow::Event} replies until the agent shuts down.
    #
    # Subscribe BEFORE the first {#send} — each subscription starts from the
    # current point in time, so replies emitted earlier are not replayed.
    #
    # The pump runs on the cabi Tokio runtime and delivers events into a
    # thread-safe queue; the returned enumerator blocks on that queue. When the
    # stream ends (e.g. after {#shutdown}) the enumerator terminates.
    #
    # @return [Enumerator] lazy stream of {Blazen::Workflow::Event}
    def responses
      queue = Queue.new

      sink = Object.new
      sink.define_singleton_method(:on_event) { |event| queue.push(event) }
      sink.define_singleton_method(:on_close) { queue.push(STREAM_END) }

      # Reuse the Bot sink registry + trampolines — the cabi ContinualAgent and
      # Bot share the exact same +BlazenWorkflowEventSinkVTable+ contract.
      sink_id = Blazen::Bots.register_sink(sink)

      vtable = Blazen::FFI::BlazenWorkflowEventSinkVTable.new
      vtable[:user_data]      = ::FFI::Pointer.new(sink_id)
      vtable[:drop_user_data] = Blazen::Bots::DROP_SINK_USER_DATA_FN
      vtable[:on_event]       = Blazen::Bots::ON_EVENT_FN
      vtable[:on_close]       = Blazen::Bots::ON_CLOSE_FN

      # +blazen_continual_agent_responses+ CONSUMES the sink's +user_data+ on
      # every path (success or error it invokes +drop_user_data+, which
      # unregisters the slot), so once we call it the cabi owns the
      # registration lifetime.
      out_err = ::FFI::MemoryPointer.new(:pointer)
      Blazen::FFI.blazen_continual_agent_responses(@ptr, vtable, out_err)
      Blazen::FFI.check_error!(out_err)

      Enumerator.new do |yielder|
        loop do
          item = queue.pop
          break if item == STREAM_END

          yielder << item
        end
      end.lazy
    end

    # Captures a resumable snapshot of the agent's current state, encoded as a
    # JSON string, without stopping the loop. Feed the result back to
    # {ContinualAgent.resume} on a freshly configured agent.
    #
    # @return [String] the snapshot JSON
    def snapshot
      out_json = ::FFI::MemoryPointer.new(:pointer)
      out_err = ::FFI::MemoryPointer.new(:pointer)
      Blazen::FFI.blazen_continual_agent_snapshot_blocking(@ptr, out_json, out_err)
      Blazen::FFI.check_error!(out_err)
      Blazen::FFI.consume_cstring(out_json.read_pointer)
    end

    # Shuts the agent down: terminates the live event loop. After this, {#send}
    # / {#emit_event} raise.
    # @return [void]
    def shutdown
      out_err = ::FFI::MemoryPointer.new(:pointer)
      Blazen::FFI.blazen_continual_agent_shutdown(@ptr, out_err)
      Blazen::FFI.check_error!(out_err)
      nil
    end

    # ---------------------------------------------------------------------
    # Builders
    # ---------------------------------------------------------------------

    # Constructs and starts a {ContinualAgent}: builds the native handle from
    # +provider+ + +config+ + +tools+ (+ optional +context_provider+ /
    # +reactions+), then wires the live workflow and starts its loop.
    #
    # @param provider [Blazen::LlmProvider, #as_llm_provider] backing provider
    # @param config [BotConfig] configuration knobs
    # @param tool_handler [#call] callable taking +(tool_name, args_hash)+
    # @param tools [Array<Blazen::Llm::Tool>] declared tools (consumed)
    # @param context_provider [#call, nil] optional per-turn hook taking
    #   +(event_json)+ and returning a String injected into the system prompt
    # @param reactions [Hash{String=>#call}] event-type => step-handler block
    #   (each block takes a {Blazen::Workflow::Event} and returns a
    #   {Blazen::Workflow::StepOutput} or nil)
    # @param blocking [Boolean] when true, drive the synchronous +_blocking+
    #   build path; otherwise await the async future
    # @return [ContinualAgent]
    def self.start(provider:, config:, tool_handler:, tools: [],
                   context_provider: nil, reactions: {}, blocking: true)
      construct(
        provider: provider, config: config, tool_handler: tool_handler,
        tools: tools, context_provider: context_provider, reactions: reactions,
      ) do |agent|
        if blocking
          out_err = ::FFI::MemoryPointer.new(:pointer)
          Blazen::FFI.blazen_continual_agent_build_blocking(agent.ptr, out_err)
          Blazen::FFI.check_error!(out_err)
        else
          fut = Blazen::FFI.blazen_continual_agent_build(agent.ptr)
          raise Blazen::InternalError, "blazen_continual_agent_build returned null" if fut.nil? || fut.null?

          Blazen::FFI.await_future(fut) do |f|
            out_err = ::FFI::MemoryPointer.new(:pointer)
            Blazen::FFI.blazen_future_take_unit(f, out_err)
            Blazen::FFI.check_error!(out_err)
          end
        end
        agent
      end
    end

    # Constructs a {ContinualAgent} and resumes it from a previously captured
    # {#snapshot}. The supplied +config+ / +tools+ / +reactions+ /
    # +subscriptions+ MUST match the configuration the snapshot was taken
    # under.
    #
    # @param provider [Blazen::LlmProvider, #as_llm_provider] backing provider
    # @param config [BotConfig] configuration knobs (must match the snapshot)
    # @param snapshot_json [String] the snapshot produced by {#snapshot}
    # @param tool_handler [#call] callable taking +(tool_name, args_hash)+
    # @param tools [Array<Blazen::Llm::Tool>] declared tools (consumed)
    # @param context_provider [#call, nil] optional per-turn hook
    # @param reactions [Hash{String=>#call}] event-type => step-handler block
    # @param blocking [Boolean] when true, drive the synchronous +_blocking+
    #   resume path; otherwise await the async future
    # @return [ContinualAgent]
    def self.resume(provider:, config:, snapshot_json:, tool_handler:, tools: [],
                    context_provider: nil, reactions: {}, blocking: true)
      construct(
        provider: provider, config: config, tool_handler: tool_handler,
        tools: tools, context_provider: context_provider, reactions: reactions,
      ) do |agent|
        if blocking
          out_err = ::FFI::MemoryPointer.new(:pointer)
          Blazen::FFI.with_cstring(snapshot_json.to_s) do |snap|
            Blazen::FFI.blazen_continual_agent_resume_blocking(agent.ptr, snap, out_err)
          end
          Blazen::FFI.check_error!(out_err)
        else
          fut =
            Blazen::FFI.with_cstring(snapshot_json.to_s) do |snap|
              Blazen::FFI.blazen_continual_agent_resume(agent.ptr, snap)
            end
          raise Blazen::InternalError, "blazen_continual_agent_resume returned null" if fut.nil? || fut.null?

          Blazen::FFI.await_future(fut) do |f|
            out_err = ::FFI::MemoryPointer.new(:pointer)
            Blazen::FFI.blazen_future_take_unit(f, out_err)
            Blazen::FFI.check_error!(out_err)
          end
        end
        agent
      end
    end

    # @api private
    # Shared marshalling for {.start} / {.resume}: validates inputs, registers
    # all Ruby-side callbacks (tool handler, optional context provider, each
    # reaction step handler), builds the flat +blazen_continual_agent_new+ call,
    # and yields the freshly constructed (but not-yet-built) {ContinualAgent}
    # to the supplied block, which performs the build/resume step.
    #
    # The cabi CONSUMES the tool-handler, context-provider, and reaction
    # vtables on ALL paths (invoking each +drop_user_data+, which unregisters
    # the corresponding registry slot) — so after a successful
    # +blazen_continual_agent_new+ the cabi owns every callback's lifetime. If
    # we raise BEFORE the cabi call, the +ensure+ arm unregisters the leaked
    # slots itself.
    def self.construct(provider:, config:, tool_handler:, tools:,
                       context_provider:, reactions:)
      unless config.is_a?(BotConfig)
        raise ArgumentError, "config must be a Blazen::BotConfig (got #{config.class})"
      end

      llm_provider =
        if provider.is_a?(Blazen::LlmProvider)
          provider.as_llm_provider
        elsif provider.respond_to?(:as_llm_provider)
          provider.as_llm_provider
        else
          raise ArgumentError,
                "provider must be a Blazen::LlmProvider or respond to #as_llm_provider"
        end
      unless llm_provider.is_a?(Blazen::LlmProvider)
        raise ArgumentError,
              "#as_llm_provider must return a Blazen::LlmProvider (got #{llm_provider.class})"
      end
      unless tool_handler.respond_to?(:call)
        raise ArgumentError, "tool_handler must respond to #call(tool_name, args_hash)"
      end
      if !context_provider.nil? && !context_provider.respond_to?(:call)
        raise ArgumentError, "context_provider must respond to #call(event_json) or be nil"
      end

      reactions ||= {}
      unless reactions.is_a?(Hash)
        raise ArgumentError, "reactions must be a Hash of { event_type => callable }"
      end
      reactions.each do |event_type, handler|
        unless event_type.respond_to?(:to_s) && handler.respond_to?(:call)
          raise ArgumentError, "each reaction must map an event-type String to a callable"
        end
      end

      tool_array = Array(tools)
      tool_array.each do |tool|
        raise ArgumentError, "tools entries must be Blazen::Llm::Tool" \
          unless tool.is_a?(Blazen::Llm::Tool)
      end

      # Keep every transient FFI buffer (string arrays, the reaction-handler
      # struct buffer) alive for the duration of the +_new+ call.
      keepalive = []

      # Register the Ruby-side tool handler (reuse the Agent registry +
      # trampolines — the cabi ContinualAgent and Agent share the exact same
      # +BlazenToolHandlerVTable+ contract).
      tool_id = Blazen::Agents.register_tool_handler(tool_handler)
      registered_tool = true

      # Optional per-turn context provider. When omitted, the cabi expects a
      # null +provide+ fn-pointer + null +user_data+ + null +drop_user_data+
      # (the entire vtable is left untouched / not consumed).
      context_id = nil
      registered_context = false

      # Reaction step handlers — one registry slot per event type.
      reaction_ids = []
      registered_reactions = []

      begin
        # --- tool handler vtable ---
        tool_vtable = Blazen::FFI::BlazenToolHandlerVTable.new
        tool_vtable[:user_data]      = ::FFI::Pointer.new(tool_id)
        tool_vtable[:drop_user_data] = Blazen::Agents::DROP_TOOL_USER_DATA_FN
        tool_vtable[:execute]        = Blazen::Agents::EXECUTE_FN

        # --- context-provider vtable (or the null-omitted form) ---
        # A freshly-allocated FFI::Struct is backed by a zeroed MemoryPointer,
        # so when no context provider is supplied every field is already NULL
        # (user_data, drop_user_data, provide) — exactly the "omitted" form the
        # cabi expects. We must NOT explicitly assign ::FFI::Pointer::NULL to
        # the callback-typed :drop_user_data / :provide fields: the ffi gem
        # (>= 1.17) rejects a bare pointer for a :function field with a
        # TypeError. Leave them at their zero default instead.
        ctx_vtable = Blazen::FFI::BlazenContextProviderVTable.new
        unless context_provider.nil?
          context_id = Blazen::ContextProviders.register(context_provider)
          registered_context = true
          ctx_vtable[:user_data]      = ::FFI::Pointer.new(context_id)
          ctx_vtable[:drop_user_data] = Blazen::ContextProviders::DROP_USER_DATA_FN
          ctx_vtable[:provide]        = Blazen::ContextProviders::PROVIDE_FN
        end

        # --- reaction event-type string array + parallel step-handler vtable
        #     array (BlazenStepHandlerVTable values, by-value, contiguous) ---
        reaction_pairs = reactions.to_a
        reactions_count = reaction_pairs.length
        if reactions_count.zero?
          reaction_types_ptr = ::FFI::Pointer::NULL
          reaction_handlers_ptr = ::FFI::Pointer::NULL
        else
          type_str_ptrs = reaction_pairs.map { |(et, _)| ::FFI::MemoryPointer.from_string(et.to_s) }
          keepalive.concat(type_str_ptrs)
          reaction_types_ptr = ::FFI::MemoryPointer.new(:pointer, reactions_count)
          keepalive << reaction_types_ptr
          type_str_ptrs.each_with_index { |sp, i| reaction_types_ptr[i].write_pointer(sp) }

          struct_size = Blazen::FFI::BlazenStepHandlerVTable.size
          reaction_handlers_ptr = ::FFI::MemoryPointer.new(struct_size, reactions_count)
          keepalive << reaction_handlers_ptr
          reaction_pairs.each_with_index do |(_et, handler), i|
            rid = Blazen::Workflow.register_step_handler(handler)
            reaction_ids << rid
            registered_reactions << rid
            slot = Blazen::FFI::BlazenStepHandlerVTable.new(reaction_handlers_ptr + (i * struct_size))
            slot[:user_data]      = ::FFI::Pointer.new(:void, rid)
            slot[:drop_user_data] = Blazen::Workflow::DROP_USER_DATA_FN
            slot[:invoke]         = Blazen::Workflow::INVOKE_FN
          end
        end

        # --- tools array (consumed) ---
        tool_ptrs = tool_array.map(&:consume!)
        tools_arr =
          if tool_ptrs.empty?
            ::FFI::Pointer::NULL
          else
            buf = ::FFI::MemoryPointer.new(:pointer, tool_ptrs.length)
            keepalive << buf
            tool_ptrs.each_with_index { |p, i| buf[i].write_pointer(p) }
            buf
          end

        # --- subscriptions array ---
        subs = config.native_subscriptions
        if subs.empty?
          subs_ptr = ::FFI::Pointer::NULL
          subs_count = 0
        else
          sub_str_ptrs = subs.map { |s| ::FFI::MemoryPointer.from_string(s) }
          keepalive.concat(sub_str_ptrs)
          subs_ptr = ::FFI::MemoryPointer.new(:pointer, sub_str_ptrs.length)
          keepalive << subs_ptr
          sub_str_ptrs.each_with_index { |sp, i| subs_ptr[i].write_pointer(sp) }
          subs_count = sub_str_ptrs.length
        end

        scalars = config.to_native_scalars

        out_agent = ::FFI::MemoryPointer.new(:pointer)
        out_err = ::FFI::MemoryPointer.new(:pointer)
        Blazen::FFI.with_cstring(config.native_system_prompt) do |sp|
          Blazen::FFI.with_cstring(scalars[:time_timezone]) do |tz|
            Blazen::FFI.with_cstring(scalars[:tick_cron]) do |cron|
              Blazen::FFI.blazen_continual_agent_new(
                llm_provider.ptr,
                tools_arr, tool_ptrs.length,
                tool_vtable,
                ctx_vtable,
                reaction_types_ptr, reaction_handlers_ptr, reactions_count,
                sp,
                scalars[:max_iterations],
                scalars[:history_tokens],
                scalars[:idle_timeout_ms],
                scalars[:cost_budget_usd],
                scalars[:summarize],
                scalars[:time_enabled],
                tz,
                scalars[:time_fixed_epoch_ms],
                scalars[:tick_interval_ms],
                cron,
                scalars[:tick_use_time_timezone],
                subs_ptr, subs_count,
                scalars[:stream_agent_events],
                out_agent, out_err,
              )
            end
          end
        end

        # The cabi CONSUMED every foreign vtable (tool handler, context
        # provider, each reaction handler) on ALL paths — success and failure
        # alike — invoking each +drop_user_data+ (which unregistered our
        # registry slots). So regardless of the result, the cabi now owns those
        # lifetimes: clear our "must-clean-up" flags before checking the error.
        registered_tool = false
        registered_context = false
        registered_reactions = []
        Blazen::FFI.check_error!(out_err)

        agent = new(out_agent.read_pointer)
        yield(agent)
      ensure
        # Defensive cleanup: only fires if we raised BEFORE the cabi consumed
        # the vtables (e.g. an ArgumentError, or a Ruby exception while building
        # the argument buffers). After a successful +blazen_continual_agent_new+
        # every flag is cleared, so this is a no-op on the happy path.
        Blazen::Agents.unregister_tool_handler(tool_id) if registered_tool
        Blazen::ContextProviders.unregister(context_id) if registered_context && context_id
        registered_reactions.each { |rid| Blazen::Workflow.unregister_step_handler(rid) }
        # Keep transient buffers referenced until the native call has returned.
        keepalive.clear
      end
    end
    private_class_method :construct
  end
end
