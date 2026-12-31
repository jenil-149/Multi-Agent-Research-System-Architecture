// @vitest-environment jsdom
import { act, cleanup, renderHook } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { useDownstreamWebSocket } from "../src/hooks/useDownstreamWebSocket";

class SocketStub {
  static instances: SocketStub[] = [];
  onopen: (() => void) | null = null;
  onmessage: ((event: MessageEvent) => void) | null = null;
  onerror: (() => void) | null = null;
  onclose: (() => void) | null = null;
  close = vi.fn();
  constructor() {
    SocketStub.instances.push(this);
  }
}
afterEach(() => {
  SocketStub.instances = [];
  cleanup();
  vi.unstubAllGlobals();
});

describe("downstream REST status synchronization", () => {
  it.each(["failed", "FAILED", "error", "Error"])("stops processing for %s with no socket", (initialStatus) => {
    const { result } = renderHook(() => useDownstreamWebSocket(null, { initialStatus }));
    expect(result.current.status).toBe("FAILED");
    expect(result.current.isRunning).toBe(false);
    expect(result.current.isCompleted).toBe(false);
  });

  it.each(["failed", "ERROR"])("preserves %s while connecting a real review", (initialStatus) => {
    vi.stubGlobal("WebSocket", SocketStub);
    const { result } = renderHook(() => useDownstreamWebSocket("r1", { initialStatus }));
    expect(result.current.status).toBe("FAILED");
    expect(result.current.isRunning).toBe(false);
  });

  it("handles a REST failure that arrives after mount", () => {
    const { result, rerender } = renderHook(({ initialStatus }) =>
      useDownstreamWebSocket(null, { initialStatus }), { initialProps: { initialStatus: "report_synthesis" } });
    expect(result.current.isRunning).toBe(true);
    rerender({ initialStatus: "failed" });
    expect(result.current.status).toBe("FAILED");
    expect(result.current.isRunning).toBe(false);
  });

  it("keeps a completed pipeline completed when stale failure status arrives", () => {
    const { result } = renderHook(() => useDownstreamWebSocket(null, { initialCompleted: true, initialStatus: "failed" }));
    expect(result.current.status).toBe("COMPLETED");
    expect(result.current.isCompleted).toBe(true);
    expect(result.current.stages.every((s) => s.status === "completed")).toBe(true);
  });

  it.each([
    ["pdf_extraction", 0], ["vector_embedding", 1], ["gap_analysis", 2],
    ["citation_verification", 3], ["report_synthesis", 4],
  ])("resumes at %s without resetting earlier stages", (initialStatus, index) => {
    vi.stubGlobal("WebSocket", SocketStub);
    const { result } = renderHook(() => useDownstreamWebSocket("r1", { initialStatus }));
    expect(result.current.stages.map((s) => s.status)).toEqual(
      Array.from({ length: 5 }, (_, i) => i < index ? "completed" : i === index ? "running" : "pending"),
    );
    expect(result.current.isRunning).toBe(true);
    result.current.stages.slice(0, index).forEach((s) => expect(s.result).toBeTruthy());
  });

  it("defaults stage 0 to running when opening a live review before initialStatus resolves", () => {
    vi.stubGlobal("WebSocket", SocketStub);
    const { result } = renderHook(() => useDownstreamWebSocket("r1"));
    expect(result.current.stages[0]?.status).toBe("running");
    expect(result.current.stages.slice(1).every((s) => s.status === "pending")).toBe(true);
    expect(result.current.isRunning).toBe(true);
  });

  it("does not close or reconnect WebSocket when initialStatus updates from REST", () => {
    vi.stubGlobal("WebSocket", SocketStub);
    const { result, rerender } = renderHook(
      ({ initialStatus }: { initialStatus?: string }) =>
        useDownstreamWebSocket("r1", { initialStatus }),
      { initialProps: { initialStatus: undefined } }
    );
    expect(SocketStub.instances).toHaveLength(1);
    const firstSocket = SocketStub.instances[0]!;

    rerender({ initialStatus: "vector_embedding" });
    expect(SocketStub.instances).toHaveLength(1);
    expect(firstSocket.close).not.toHaveBeenCalled();
    expect(result.current.stages[0]?.status).toBe("completed");
    expect(result.current.stages[1]?.status).toBe("running");

    // Stale earlier REST snapshot must not regress WebSocket progress
    rerender({ initialStatus: "pdf_extraction" });
    expect(result.current.stages[1]?.status).toBe("running");
  });

  it("fires onComplete only once when both REPORT_SYNTHESIS and COMPLETED arrive", () => {
    vi.stubGlobal("WebSocket", SocketStub);
    const onComplete = vi.fn();
    const { result } = renderHook(() => useDownstreamWebSocket("r1", { onComplete }));
    const ws = SocketStub.instances[0]!;

    act(() => {
      ws.onmessage?.({
        data: JSON.stringify({ stage: "REPORT_SYNTHESIS", status: "completed" }),
      } as MessageEvent);
      ws.onmessage?.({
        data: JSON.stringify({ event: "completed", stage: "COMPLETED", status: "completed" }),
      } as MessageEvent);
    });

    expect(result.current.isCompleted).toBe(true);
    expect(onComplete).toHaveBeenCalledTimes(1);
  });
});
