# frozen_string_literal: true

require "json"

module Blazen
  # Always-on conversational agent backed by the cabi +BlazenBot+ surface.
  #
  # A {Bot} wraps a running, event-driven agent loop: configure it via
  # {Bot.build} (provider + tools + tool handler + knobs), then drive it with
  # {Bot#send}, consume replies via {Bot#responses}, and tear it down with
  # {Bot#shutdown}. Tools are registered exactly as {Blazen::Agents.new} does —
  # through the same {Blazen::FFI::BlazenToolHandlerVTable} trampoline.
  #
  # @example Drive a bot and print its replies
  #   bot = Blazen::Bot.build(
  #     provider: Blazen::OpenAiProvider.new(api_key: key),
  #     system_prompt: "Be concise.",
  #     tools: [],
  #     tool_handler: ->(_name, _args) { {} },
  #   )
  #   replies = bot.responses
  #   bot.send("Hello!")            # NOTE: real method, shadows Object#send
  #   replies.each { |event| puts event.data["text"] }
  #
  # @note +Bot#send+ shadows +Object#send+
  #   Ruby's +Object#send+ (the reflective method invoker) is shadowed here by
  #   {Bot#send}, which posts a message into the bot. This is intentional and
  #   matches the cross-binding consumer name (+send+). If you need the
  #   reflective invoker on a {Bot} instance, use +Object#__send__+ (or
  #   +public_send+). Aliases {Bot#say} and {Bot#message} are also provided.
  module Bots
    # Ruby-side event-sink callback registry. Same indirection rationale as the
    # tool-handler registry in {Blazen::Agents}: the C ABI hands back an opaque
    # +user_data+ pointer, and we can't stuff a GC-tracked Ruby object into it,
    # so we key a module-level hash by a monotonic integer ID and cast that ID
    # to +void*+.
    @sink_registry = {}
    @sink_registry_mutex = Mutex.new
    @next_sink_id = 0

    # @api private
    # @return [Integer] new registry ID
    def self.register_sink(sink)
      @sink_registry_mutex.synchronize do
        @next_sink_id += 1
        id = @next_sink_id
        @sink_registry[id] = sink
        id
      end
    end

    # @api private
    def self.unregister_sink(id)
      @sink_registry_mutex.synchronize { @sink_registry.delete(id) }
    end

    # @api private
    def self.lookup_sink(id)
      @sink_registry_mutex.synchronize { @sink_registry[id] }
    end

    # +on_event+ thunk for the +BlazenWorkflowEventSinkVTable+. Looks up the
    # Ruby-side sink by its registry ID (passed back as +user_data+), wraps the
    # caller-owned +BlazenEvent *+ in a {Blazen::Workflow::Event}, and hands it
    # to the sink. The event pointer is owned by the callback: we wrap it with
    # +owned: true+ so the +Event+'s +AutoPointer+ frees it via
    # +blazen_event_free+ once the Ruby object is GC'd.
    ON_EVENT_FN = ::FFI::Function.new(
      :void,
      %i[pointer pointer],
      proc do |user_data_ptr, event_ptr|
        id = user_data_ptr.address
        sink = lookup_sink(id)
        event = Blazen::Workflow::Event.new(event_ptr, owned: true)
        if sink.nil?
          warn "[blazen] bot response sink not found for id=#{id}"
          event.dispose!
          next
        end

        begin
          sink.on_event(event)
        rescue StandardError => e
          warn "[blazen] bot response sink raised: #{e.class}: #{e.message}"
          warn e.backtrace.join("\n") if e.backtrace
        end
      end,
      blocking: true,
    )

    # +on_close+ thunk: signals end-of-stream to the Ruby sink, then drops the
    # registry slot. (The cabi calls +drop_user_data+ separately when the
    # native sink wrapper drops; both fire exactly once.)
    ON_CLOSE_FN = ::FFI::Function.new(
      :void,
      [:pointer],
      proc do |user_data_ptr|
        id = user_data_ptr.address
        sink = lookup_sink(id)
        begin
          sink&.on_close
        rescue StandardError => e
          warn "[blazen] bot response sink on_close raised: #{e.class}: #{e.message}"
        end
      end,
      blocking: true,
    )

    # +drop_user_data+ thunk: releases the registry slot when the native sink
    # wrapper drops (after the stream ends).
    DROP_SINK_USER_DATA_FN = ::FFI::Function.new(
      :void,
      [:pointer],
      proc do |user_data_ptr|
        unregister_sink(user_data_ptr.address)
      end,
    )
  end

  # A running, always-on conversational agent. Wraps +BlazenBot *+.
  #
  # Construct via {Bot.build} / {Bot.build_blocking}; user code shouldn't call
  # +.new+ directly.
  class Bot
    # @api private
    # @param raw_ptr [::FFI::Pointer] caller-owned +BlazenBot *+
    def initialize(raw_ptr)
      if raw_ptr.nil? || raw_ptr.null?
        raise Blazen::InternalError, "Bot: native constructor returned null"
      end

      @ptr = ::FFI::AutoPointer.new(raw_ptr, Blazen::FFI.method(:blazen_bot_free))
    end

    # @return [::FFI::AutoPointer]
    attr_reader :ptr

    # Sends a message into the bot, driving one agentic turn. Non-blocking: the
    # reply arrives on the {#responses} stream.
    #
    # @note This is a real instance method that SHADOWS +Object#send+. Calling
    #   +bot.send("hi")+ posts a message; use +bot.__send__(:meth, ...)+ for
    #   reflective invocation.
    #
    # @param text [String] the user message
    # @return [self]
    def send(text)
      out_err = ::FFI::MemoryPointer.new(:pointer)
      Blazen::FFI.with_cstring(text.to_s) do |t|
        Blazen::FFI.blazen_bot_send(@ptr, t, out_err)
      end
      Blazen::FFI.check_error!(out_err)
      self
    end
    alias say send
    alias message send

    # Subscribes to the bot's reply stream and returns a lazy {Enumerator} that
    # yields {Blazen::Workflow::Event} replies until the bot shuts down.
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
      sink.define_singleton_method(:on_close) { queue.push(:__blazen_bot_stream_end__) }

      sink_id = Blazen::Bots.register_sink(sink)

      vtable = Blazen::FFI::BlazenWorkflowEventSinkVTable.new
      vtable[:user_data]      = ::FFI::Pointer.new(sink_id)
      vtable[:drop_user_data] = Blazen::Bots::DROP_SINK_USER_DATA_FN
      vtable[:on_event]       = Blazen::Bots::ON_EVENT_FN
      vtable[:on_close]       = Blazen::Bots::ON_CLOSE_FN

      # +blazen_bot_responses+ CONSUMES the sink's +user_data+ on every path
      # (success or error it invokes +drop_user_data+, which unregisters the
      # slot), so once we call it the cabi owns the registration lifetime.
      out_err = ::FFI::MemoryPointer.new(:pointer)
      Blazen::FFI.blazen_bot_responses(@ptr, vtable, out_err)
      Blazen::FFI.check_error!(out_err)

      Enumerator.new do |yielder|
        loop do
          item = queue.pop
          break if item == :__blazen_bot_stream_end__

          yielder << item
        end
      end.lazy
    end

    # Shuts the bot down: terminates the live event loop. After this, {#send}
    # raises.
    # @return [void]
    def shutdown
      out_err = ::FFI::MemoryPointer.new(:pointer)
      Blazen::FFI.blazen_bot_shutdown(@ptr, out_err)
      Blazen::FFI.check_error!(out_err)
      nil
    end

    # ---------------------------------------------------------------------
    # Builders
    # ---------------------------------------------------------------------

    # Builds and starts a {Bot}.
    #
    # @param provider [Blazen::LlmProvider, #as_llm_provider] backing provider
    # @param tool_handler [#call] callable taking +(tool_name, args_hash)+
    # @param tools [Array<Blazen::Llm::Tool>] declared tools (consumed)
    # @param system_prompt [String, nil] optional system prompt
    # @param max_iterations [Integer] cap on agentic tool-call rounds per turn
    # @param history_tokens [Integer] conversation-memory token budget
    # @param idle_timeout_ms [Integer, nil] shut down after this idle window;
    #   +nil+ disables the idle timeout
    # @param cost_budget_usd [Float, nil] abort once accumulated LLM cost
    #   exceeds this ceiling; +nil+ disables the budget guard
    # @param inject_time [Boolean] prepend current UTC time + add the
    #   current-time tool each turn
    # @param summarize [Boolean] compact history via LLM summarization
    # @return [Bot]
    def self.build(provider:, tool_handler:, tools: [], system_prompt: nil,
                   max_iterations: 16, history_tokens: 8192, idle_timeout_ms: nil,
                   cost_budget_usd: nil, inject_time: false, summarize: false)
      build_internal(
        provider: provider, tool_handler: tool_handler, tools: tools,
        system_prompt: system_prompt, max_iterations: max_iterations,
        history_tokens: history_tokens, idle_timeout_ms: idle_timeout_ms,
        cost_budget_usd: cost_budget_usd, inject_time: inject_time,
        summarize: summarize, blocking: false,
      )
    end

    # Synchronous variant of {Bot.build}.
    # @return [Bot]
    def self.build_blocking(provider:, tool_handler:, tools: [], system_prompt: nil,
                            max_iterations: 16, history_tokens: 8192, idle_timeout_ms: nil,
                            cost_budget_usd: nil, inject_time: false, summarize: false)
      build_internal(
        provider: provider, tool_handler: tool_handler, tools: tools,
        system_prompt: system_prompt, max_iterations: max_iterations,
        history_tokens: history_tokens, idle_timeout_ms: idle_timeout_ms,
        cost_budget_usd: cost_budget_usd, inject_time: inject_time,
        summarize: summarize, blocking: true,
      )
    end

    # @api private
    def self.build_internal(provider:, tool_handler:, tools:, system_prompt:,
                            max_iterations:, history_tokens:, idle_timeout_ms:,
                            cost_budget_usd:, inject_time:, summarize:, blocking:)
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

      tool_array = Array(tools)
      tool_array.each do |tool|
        raise ArgumentError, "tools entries must be Blazen::Llm::Tool" \
          unless tool.is_a?(Blazen::Llm::Tool)
      end

      # Reuse the Agent tool-handler registry + trampolines — the cabi Bot and
      # Agent share the exact same +BlazenToolHandlerVTable+ contract.
      tool_id = Blazen::Agents.register_tool_handler(tool_handler)
      registered = true

      begin
        vtable = Blazen::FFI::BlazenToolHandlerVTable.new
        vtable[:user_data]      = ::FFI::Pointer.new(tool_id)
        vtable[:drop_user_data] = Blazen::Agents::DROP_TOOL_USER_DATA_FN
        vtable[:execute]        = Blazen::Agents::EXECUTE_FN

        tool_ptrs = tool_array.map(&:consume!)
        tools_arr =
          if tool_ptrs.empty?
            ::FFI::Pointer::NULL
          else
            buf = ::FFI::MemoryPointer.new(:pointer, tool_ptrs.length)
            tool_ptrs.each_with_index { |p, i| buf[i].write_pointer(p) }
            buf
          end

        idle = idle_timeout_ms.nil? ? -1 : idle_timeout_ms.to_i
        budget = cost_budget_usd.nil? ? -1.0 : cost_budget_usd.to_f

        out_builder = ::FFI::MemoryPointer.new(:pointer)
        out_err = ::FFI::MemoryPointer.new(:pointer)
        Blazen::FFI.with_cstring(system_prompt) do |sp|
          Blazen::FFI.blazen_bot_builder_new(
            llm_provider.ptr, sp, tools_arr, tool_ptrs.length, vtable,
            max_iterations.to_i, history_tokens.to_i, idle, budget,
            inject_time ? true : false, summarize ? true : false,
            out_builder, out_err,
          )
        end
        # The cabi consumed the tool-handler vtable (its +drop_user_data+ now
        # owns the registry slot's lifetime), so leave +registered+ alone here.
        registered = false
        Blazen::FFI.check_error!(out_err)

        builder_ptr = out_builder.read_pointer
        if builder_ptr.null?
          raise Blazen::InternalError, "blazen_bot_builder_new returned null builder"
        end
        builder = ::FFI::AutoPointer.new(builder_ptr, Blazen::FFI.method(:blazen_bot_builder_free))

        if blocking
          out_bot = ::FFI::MemoryPointer.new(:pointer)
          build_err = ::FFI::MemoryPointer.new(:pointer)
          Blazen::FFI.blazen_bot_builder_build_blocking(builder, out_bot, build_err)
          Blazen::FFI.check_error!(build_err)
          new(out_bot.read_pointer)
        else
          fut = Blazen::FFI.blazen_bot_builder_build(builder)
          raise Blazen::InternalError, "blazen_bot_builder_build returned null" if fut.nil? || fut.null?

          Blazen::FFI.await_future(fut) do |f|
            out_bot = ::FFI::MemoryPointer.new(:pointer)
            build_err = ::FFI::MemoryPointer.new(:pointer)
            Blazen::FFI.blazen_future_take_bot(f, out_bot, build_err)
            Blazen::FFI.check_error!(build_err)
            new(out_bot.read_pointer)
          end
        end
      ensure
        # If we raised BEFORE handing the vtable to the cabi, unregister the
        # leaked handler slot. After a successful +blazen_bot_builder_new+ the
        # cabi owns the lifetime via +drop_user_data+ (+registered+ is false).
        Blazen::Agents.unregister_tool_handler(tool_id) if registered
      end
    end
    private_class_method :build_internal
  end
end
