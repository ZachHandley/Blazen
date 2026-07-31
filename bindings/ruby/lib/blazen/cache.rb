# frozen_string_literal: true

module Blazen
  # Prompt/context caching policy for a {Blazen::Llm::ModelRequest}.
  #
  # Mirrors the core +CachePolicy+ enum. Construct via the class methods, then
  # pass the instance to {Blazen::Llm::ModelRequest}'s +cache:+ keyword (the
  # request clones the inner policy; this wrapper retains ownership of its
  # handle and frees it on GC).
  #
  # @example Pin two explicit cache breakpoints
  #   req = Blazen::Llm::ModelRequest.new(
  #     messages: [msg],
  #     cache: Blazen::CachePolicy.explicit(2),
  #   )
  #
  # @example Reference a provider-managed cache by id
  #   handle = manager.create(request)
  #   req = Blazen::Llm::ModelRequest.new(
  #     messages: [msg],
  #     cache: Blazen::CachePolicy.handle(handle.id),
  #   )
  class CachePolicy
    # @return [::FFI::AutoPointer] the underlying +BlazenCachePolicy *+
    attr_reader :ptr

    # @api private
    # @param raw_ptr [::FFI::Pointer] a caller-owned +BlazenCachePolicy *+
    def initialize(raw_ptr)
      if raw_ptr.nil? || raw_ptr.null?
        raise Blazen::InternalError, "CachePolicy: native constructor returned null"
      end

      @ptr = ::FFI::AutoPointer.new(raw_ptr, Blazen::FFI.method(:blazen_cache_policy_free))
    end

    # The default-on behavior: each provider caches its stable prefix natively.
    # @return [CachePolicy]
    def self.auto
      new(Blazen::FFI.blazen_cache_policy_auto)
    end

    # Disables caching where the provider allows.
    # @return [CachePolicy]
    def self.off
      new(Blazen::FFI.blazen_cache_policy_off)
    end

    # Pins +breakpoints+ explicit cache breakpoints.
    # @param breakpoints [Integer] number of breakpoints (0..255)
    # @return [CachePolicy]
    def self.explicit(breakpoints)
      new(Blazen::FFI.blazen_cache_policy_explicit(breakpoints.to_i))
    end

    # References a provider-managed cache by id (e.g. a {CacheHandle#id}).
    # @param id [String] the provider cache id
    # @return [CachePolicy]
    def self.handle(id)
      ptr = Blazen::FFI.with_cstring(id.to_s) do |i|
        Blazen::FFI.blazen_cache_policy_handle(i)
      end
      new(ptr)
    end
  end

  # A handle to a provider-managed cached context (e.g. Gemini
  # +cachedContents/{id}+). Returned by {CacheManager#create} / {CacheManager#get}
  # / {CacheManager#list}. Reference its {#id} on a later request via
  # {CachePolicy.handle}.
  class CacheHandle
    # @api private
    # @param raw_ptr [::FFI::Pointer] caller-owned +BlazenCacheHandle *+
    def initialize(raw_ptr)
      if raw_ptr.nil? || raw_ptr.null?
        raise Blazen::InternalError, "CacheHandle: native constructor returned null"
      end

      @ptr = ::FFI::AutoPointer.new(raw_ptr, Blazen::FFI.method(:blazen_cache_handle_free))
    end

    # @return [::FFI::AutoPointer]
    attr_reader :ptr

    # @return [String, nil] provider resource id/name
    def id
      Blazen::FFI.consume_cstring(Blazen::FFI.blazen_cache_handle_id(@ptr))
    end

    # @return [String, nil] model the cache is bound to
    def model
      Blazen::FFI.consume_cstring(Blazen::FFI.blazen_cache_handle_model(@ptr))
    end

    # @return [Integer, nil] cached token count, or +nil+ if the provider
    #   didn't report one
    def token_count
      n = Blazen::FFI.blazen_cache_handle_token_count(@ptr)
      n.negative? ? nil : n
    end

    # @return [String, nil] RFC3339 expiry timestamp, or +nil+ if unreported
    def expire_time
      Blazen::FFI.consume_cstring(Blazen::FFI.blazen_cache_handle_expire_time(@ptr))
    end
  end

  # Builder for a {CacheManager#create} request. Wraps
  # +BlazenCacheCreateRequest *+.
  #
  # @example
  #   req = Blazen::CacheCreateRequest.new(model: "gemini-2.5-pro")
  #   req.add_message(Blazen::Llm::ChatMessage.new(role: "user", content: big_context))
  #   req.ttl_seconds = 3600
  #   handle = manager.create(req)
  class CacheCreateRequest
    # @api private
    # @return [::FFI::AutoPointer]
    attr_reader :ptr

    # @param model [String] model to bind the cache to
    def initialize(model:)
      ptr = Blazen::FFI.with_cstring(model.to_s) do |m|
        Blazen::FFI.blazen_cache_create_request_new(m)
      end
      if ptr.nil? || ptr.null?
        raise Blazen::InternalError, "blazen_cache_create_request_new returned null"
      end

      @ptr = ::FFI::AutoPointer.new(ptr, Blazen::FFI.method(:blazen_cache_create_request_free))
    end

    # Pushes a message onto the cache content. CONSUMES +message+.
    # @param message [Blazen::Llm::ChatMessage]
    # @return [self]
    def add_message(message)
      unless message.is_a?(Blazen::Llm::ChatMessage)
        raise ArgumentError, "message must be a Blazen::Llm::ChatMessage"
      end

      Blazen::FFI.blazen_cache_create_request_messages_push(@ptr, message.consume!)
      self
    end

    # @param value [String, nil] optional system instruction to cache
    def system=(value)
      Blazen::FFI.with_cstring(value&.to_s) do |s|
        Blazen::FFI.blazen_cache_create_request_set_system(@ptr, s)
      end
    end

    # @param value [Integer] TTL in seconds
    def ttl_seconds=(value)
      Blazen::FFI.blazen_cache_create_request_set_ttl_seconds(@ptr, value.to_i)
    end

    # @param value [String, nil] human-friendly display name
    def display_name=(value)
      Blazen::FFI.with_cstring(value&.to_s) do |d|
        Blazen::FFI.blazen_cache_create_request_set_display_name(@ptr, d)
      end
    end

    # Transfers ownership of the underlying pointer to the caller. After this
    # the request is no longer usable.
    # @return [::FFI::Pointer]
    def consume!
      raise Blazen::InternalError, "CacheCreateRequest already consumed" if @ptr.nil?

      @ptr.autorelease = false
      addr = @ptr.address
      @ptr = nil
      ::FFI::Pointer.new(addr)
    end
  end

  # Lifecycle manager for provider-managed (explicit) prompt caches.
  #
  # Construct over any per-engine LLM provider (anything that responds to
  # +#as_llm_provider+, e.g. {Blazen::OpenAiProvider}, {Blazen::GeminiProvider})
  # or an {Blazen::LlmProvider}. Call {#supports?} first to check whether the
  # wrapped provider exposes explicit caches; providers that don't raise an
  # {Blazen::UnsupportedError} from {#create} / {#get} / {#delete} and return an
  # empty array from {#list}.
  #
  # @example
  #   manager = Blazen::CacheManager.new(provider: Blazen::GeminiProvider.new(api_key: key))
  #   if manager.supports?
  #     handle = manager.create(req)
  #     manager.delete(handle.id)
  #   end
  class CacheManager
    # @api private
    # @return [::FFI::AutoPointer]
    attr_reader :ptr

    # @param provider [Blazen::LlmProvider, #as_llm_provider] backing LLM
    #   provider — either a polymorphic {Blazen::LlmProvider} or any per-engine
    #   class that responds to +:as_llm_provider+.
    def initialize(provider:)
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

      # Keep the polymorphic provider alive for the manager's lifetime — the
      # cabi clones its inner +Arc<dyn LlmProvider>+, but pinning the Ruby
      # wrapper keeps the FFI handle from being GC-freed mid-flight.
      @provider = llm_provider
      ptr = Blazen::FFI.blazen_cache_manager_new(llm_provider.ptr)
      if ptr.nil? || ptr.null?
        raise Blazen::InternalError, "blazen_cache_manager_new returned null"
      end

      @ptr = ::FFI::AutoPointer.new(ptr, Blazen::FFI.method(:blazen_cache_manager_free))
    end

    # @return [Boolean] whether the wrapped provider supports explicit caches
    def supports?
      Blazen::FFI.blazen_cache_manager_supports(@ptr)
    end

    # Creates a provider-managed cache. CONSUMES +request+.
    #
    # @param request [CacheCreateRequest]
    # @return [CacheHandle]
    def create(request)
      unless request.is_a?(CacheCreateRequest)
        raise ArgumentError, "request must be a Blazen::CacheCreateRequest"
      end

      fut = Blazen::FFI.blazen_cache_manager_create(@ptr, request.consume!)
      raise Blazen::InternalError, "blazen_cache_manager_create returned null" if fut.nil? || fut.null?

      Blazen::FFI.await_future(fut) do |f|
        out = ::FFI::MemoryPointer.new(:pointer)
        out_err = ::FFI::MemoryPointer.new(:pointer)
        Blazen::FFI.blazen_future_take_cache_handle(f, out, out_err)
        Blazen::FFI.check_error!(out_err)
        CacheHandle.new(out.read_pointer)
      end
    end

    # Synchronous variant of {#create}.
    # @param request [CacheCreateRequest]
    # @return [CacheHandle]
    def create_blocking(request)
      unless request.is_a?(CacheCreateRequest)
        raise ArgumentError, "request must be a Blazen::CacheCreateRequest"
      end

      out = ::FFI::MemoryPointer.new(:pointer)
      out_err = ::FFI::MemoryPointer.new(:pointer)
      Blazen::FFI.blazen_cache_manager_create_blocking(@ptr, request.consume!, out, out_err)
      Blazen::FFI.check_error!(out_err)
      CacheHandle.new(out.read_pointer)
    end

    # Fetches a managed cache by id.
    # @param id [String]
    # @return [CacheHandle, nil] +nil+ when no cache with that id exists
    def get(id)
      fut = Blazen::FFI.with_cstring(id.to_s) { |i| Blazen::FFI.blazen_cache_manager_get(@ptr, i) }
      raise Blazen::InternalError, "blazen_cache_manager_get returned null" if fut.nil? || fut.null?

      Blazen::FFI.await_future(fut) do |f|
        out = ::FFI::MemoryPointer.new(:pointer)
        out_err = ::FFI::MemoryPointer.new(:pointer)
        Blazen::FFI.blazen_future_take_cache_handle_option(f, out, out_err)
        Blazen::FFI.check_error!(out_err)
        handle_ptr = out.read_pointer
        handle_ptr.null? ? nil : CacheHandle.new(handle_ptr)
      end
    end

    # Synchronous variant of {#get}.
    # @param id [String]
    # @return [CacheHandle, nil]
    def get_blocking(id)
      out = ::FFI::MemoryPointer.new(:pointer)
      out_err = ::FFI::MemoryPointer.new(:pointer)
      Blazen::FFI.with_cstring(id.to_s) do |i|
        Blazen::FFI.blazen_cache_manager_get_blocking(@ptr, i, out, out_err)
      end
      Blazen::FFI.check_error!(out_err)
      handle_ptr = out.read_pointer
      handle_ptr.null? ? nil : CacheHandle.new(handle_ptr)
    end

    # Deletes a managed cache by id.
    # @param id [String]
    # @return [void]
    def delete(id)
      fut = Blazen::FFI.with_cstring(id.to_s) { |i| Blazen::FFI.blazen_cache_manager_delete(@ptr, i) }
      raise Blazen::InternalError, "blazen_cache_manager_delete returned null" if fut.nil? || fut.null?

      Blazen::FFI.await_future(fut) do |f|
        out_err = ::FFI::MemoryPointer.new(:pointer)
        Blazen::FFI.blazen_future_take_unit(f, out_err)
        Blazen::FFI.check_error!(out_err)
        nil
      end
    end

    # Synchronous variant of {#delete}.
    # @param id [String]
    # @return [void]
    def delete_blocking(id)
      out_err = ::FFI::MemoryPointer.new(:pointer)
      Blazen::FFI.with_cstring(id.to_s) do |i|
        Blazen::FFI.blazen_cache_manager_delete_blocking(@ptr, i, out_err)
      end
      Blazen::FFI.check_error!(out_err)
      nil
    end

    # Lists the managed caches the provider currently holds. Returns an empty
    # array (not an error) for providers without explicit-cache support.
    # @return [Array<CacheHandle>]
    def list
      fut = Blazen::FFI.blazen_cache_manager_list(@ptr)
      raise Blazen::InternalError, "blazen_cache_manager_list returned null" if fut.nil? || fut.null?

      Blazen::FFI.await_future(fut) do |f|
        out = ::FFI::MemoryPointer.new(:pointer)
        out_err = ::FFI::MemoryPointer.new(:pointer)
        Blazen::FFI.blazen_future_take_cache_handle_list(f, out, out_err)
        Blazen::FFI.check_error!(out_err)
        decode_list(out.read_pointer)
      end
    end

    # Synchronous variant of {#list}.
    # @return [Array<CacheHandle>]
    def list_blocking
      out = ::FFI::MemoryPointer.new(:pointer)
      out_err = ::FFI::MemoryPointer.new(:pointer)
      Blazen::FFI.blazen_cache_manager_list_blocking(@ptr, out, out_err)
      Blazen::FFI.check_error!(out_err)
      decode_list(out.read_pointer)
    end

    private

    # Decodes a +BlazenCacheHandleList *+ into an Array<CacheHandle>, then frees
    # the list. Each element is cloned into its own caller-owned handle.
    def decode_list(list_ptr)
      return [] if list_ptr.nil? || list_ptr.null?

      begin
        count = Blazen::FFI.blazen_cache_handle_list_count(list_ptr)
        (0...count).map do |i|
          CacheHandle.new(Blazen::FFI.blazen_cache_handle_list_get(list_ptr, i))
        end
      ensure
        Blazen::FFI.blazen_cache_handle_list_free(list_ptr)
      end
    end
  end
end
