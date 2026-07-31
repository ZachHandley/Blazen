# Blazen for Swift

Event-driven AI workflow engine with first-class LLM integration, exposed as
an idiomatic Swift package. The same Rust core that powers `blazen` on
crates.io, PyPI, and npm — compiled into `libblazen_uniffi` and wrapped in a
hand-written Swift API that hides every UniFFI seam.

## Status

v0 binding. SwiftPM only. The Rust core is compiled into `libblazen_uniffi`
and shipped to Apple platforms as a prebuilt `BlazenFFI.xcframework`; the
hand-written Swift API sits on top and hides every UniFFI seam. Linux requires
Swift 5.10+; macOS requires 12+.

## Install

Two consumption paths, depending on where you build from.

### Remote consumers — `.package(url:)`

External projects depend on the Blazen repo directly. This resolves against a
root `Package.swift` at the repo root whose `binaryTarget` points at the
released `BlazenFFI.xcframework.zip`:

```swift
.package(url: "https://github.com/zachhandley/Blazen", from: "0.7.0")
```

Then depend on the `BlazenSwift` product from your target. SwiftPM resolves
against the repo's **root semver tags** (`vX.Y.Z`, e.g. `v0.7.0`) — the same
tags every other Blazen artefact is cut from. Pin with `.exact("0.7.0")` for
byte-stable builds. Prebuilt binaries currently cover **macOS only** (universal
arm64 + x86_64); iOS/tvOS/watchOS device slices are not yet in the XCFramework.

### In-repo / monorepo consumers — `.package(path:)`

If you vendor or work inside the Blazen repo, consume the binding by path
against its own manifest at `bindings/swift/Package.swift`:

```swift
.package(path: "bindings/swift")
```

The path manifest links against the workspace-built `libblazen_uniffi` in
`target/release/`, so build the Rust workspace (`cargo build -p blazen-uniffi
--release`) before resolving the Swift package.

> Note: SwiftPM's `.package(url:)` can only resolve a `Package.swift` at the
> repository ROOT — it cannot target the `bindings/swift/` subdirectory. The
> root `Package.swift` exists solely to enable remote `.package(url:)`
> consumption of this subdirectory SDK; it re-declares the same `BlazenSwift`
> and `UniFFIBlazen` products so `import` statements are identical either way.

## Hello workflow

A single-step workflow that echoes its input back as a `StopEvent`. Mirrors
`Tests/BlazenSwiftTests/BlazenSwiftTests.swift::testSingleStepWorkflowRoundTrip`.

```swift
import BlazenSwift

@main
struct Hello {
    static func main() async throws {
        Blazen.initialize()
        defer { Blazen.shutdown() }

        let builder = WorkflowBuilder(name: "echo")
        _ = try builder.step(
            name: "greet",
            accepts: ["blazen::StartEvent"],
            emits: ["blazen::StopEvent"],
            handler: EchoHandler()
        )
        let workflow = try builder.build()

        let result = try await workflow.run(["name": "Zach"])
        print(result.event.eventType)   // "StopEvent"
        print(result.event.dataJson)    // {"echo":{"name":"Zach"}}
    }
}

final class EchoHandler: StepHandler, @unchecked Sendable {
    func invoke(event: Event) async throws -> StepOutput {
        let wrapped = "{\"echo\":\(event.dataJson)}"
        return .single(event: Event(eventType: "StopEvent", dataJson: wrapped))
    }
}
```

`Blazen.initialize()` is idempotent and spins up the shared Tokio runtime
that backs every `async` call. Call it once at process start.

## Async story

`StepHandler.invoke(event:)` is `async throws`; handlers run on the Blazen
runtime, awaited via Swift's native structured concurrency. Cancelling the
`Task` that owns `workflow.run(_:)` surfaces inside the handler as a thrown
`CancellationError`, which the binding folds into `BlazenError.Cancelled`.
Builder-side deadlines are available as `builder.stepTimeout(5)` and
`builder.timeout(30)` (both in seconds).

## Error handling

`BlazenError` is a flat enum carrying a single `message: String` on every
variant. UniFFI's `flat_error` representation can't transport structured
payloads, so retry hints, status codes, and request ids are folded into the
message string before crossing the FFI boundary.

```swift
do {
    let result = try await workflow.run(payload)
    handle(result)
} catch let error as BlazenError {
    switch error {
    case .Auth:         print("auth failed: \(error.message)")
    case .RateLimit:    print("rate limited: \(error.message)")
    case .Timeout:      print("timed out: \(error.message)")
    case .Validation:   print("bad input: \(error.message)")
    case .Cancelled:    print("cancelled")
    default:            print("blazen error: \(error.message)")
    }
}
```

Use the package-level `wrap(_:)` helper to fold arbitrary `Error` values
into a `BlazenError` (Swift `CancellationError` becomes `.Cancelled`,
everything else becomes `.Internal`).

## XCFramework / macOS install

How the compiled Rust core reaches your build depends on the consumption path:

- **Remote (`.package(url:)`)** — the root `Package.swift` declares a
  `binaryTarget` that downloads the released `BlazenFFI.xcframework.zip`
  (universal macOS static lib + headers) and resolves it with a
  `swift package compute-checksum` checksum. The `release-swift` CI job builds
  that XCFramework, patches the root manifest's `binaryTarget` url + checksum,
  and pushes the matching root `vX.Y.Z` tag. No local Rust build required.
- **In-repo (`.package(path: "bindings/swift")`)** — this manifest links
  against a host-compiled `libblazen_uniffi` in `target/release/` (see the
  `unsafeFlags(["-L../../target/release"])` linker setting). Build the Rust
  workspace first. Linux builds keep linking against the workspace's
  `libblazen_uniffi.{a,so}` this way.

## Where to go from here

- Quickstart: <https://blazen.dev/docs/guides/swift/quickstart>
- LLM completions: <https://blazen.dev/docs/guides/swift/llm>
- Streaming: <https://blazen.dev/docs/guides/swift/streaming>
- Agent loop: <https://blazen.dev/docs/guides/swift/agent>

## License

Blazen is licensed under the MPL-2.0. See [LICENSE](../../LICENSE) in the
workspace root.
