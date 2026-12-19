import { describe, expect, it } from "bun:test";

const { createPlugin, permissionFlags } = await import("../index.js");

describe("codex permissionFlags (BOFF-25846)", () => {
  it("plan → read-only sandbox", () => {
    expect(permissionFlags("plan")).toEqual(["--sandbox", "read-only"]);
  });

  it("acceptEdits → workspace-write sandbox", () => {
    expect(permissionFlags("acceptEdits")).toEqual([
      "--sandbox",
      "workspace-write",
    ]);
  });

  it("fullAuto → bypass approvals and sandbox (safe inside the vibe sandbox)", () => {
    expect(permissionFlags("fullAuto")).toEqual([
      "--dangerously-bypass-approvals-and-sandbox",
    ]);
  });

  it("undefined / unknown → workspace-write (never most-permissive)", () => {
    expect(permissionFlags(undefined)).toEqual([
      "--sandbox",
      "workspace-write",
    ]);
    expect(permissionFlags("bogus" as never)).toEqual([
      "--sandbox",
      "workspace-write",
    ]);
  });

  it("declares supportedPermissionModes per mode and rejects unknown modes", async () => {
    const plugin = createPlugin({ name: "test", dataDir: "/tmp" });
    const provider = plugin.providers!.ai!;

    expect(provider.getSupportedPermissionModes?.("cli")).toEqual([
      "plan",
      "acceptEdits",
      "fullAuto",
    ]);
    expect(provider.getSupportedPermissionModes?.("sdk")).toEqual([]);

    provider.setMode?.("cli");
    expect(provider.getCapabilities?.().supportedPermissionModes).toEqual([
      "plan",
      "acceptEdits",
      "fullAuto",
    ]);

    provider.setMode?.("sdk");
    expect(provider.getCapabilities?.().supportedPermissionModes).toEqual([]);

    await expect(
      provider.createSession({
        name: "bad",
        agentType: "codex",
        permissionMode: "yolo" as never,
      }),
    ).rejects.toThrow(/does not support permissionMode/i);
  });
});
