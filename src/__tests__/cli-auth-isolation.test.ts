/**
 * vibe-plugin-ai-codex CLI auth home isolation tests (BOFF-17623).
 *
 * Verifies:
 * - Default CODEX_HOME is isolated per agent instance/profile (never shared tmp/vibe-codex-home)
 * - Default CODEX_HOME is created with 0700 permissions on POSIX
 * - Explicit CODEX_HOME operator overrides are preserved
 * - Cached auth is bound to the target directory + on-disk ownership marker, so
 *   another instance modifying a shared CODEX_HOME triggers re-authentication
 * - Disposing an instance cleans up its scoped home without deleting an explicit CODEX_HOME
 */
import { afterEach, describe, expect, it } from "bun:test";
import {
  existsSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { CodexCliAdapter, createPlugin } from "../index.js";

interface SpawnRecord {
  cmd: string[];
  codexHome: string;
  openAiKey: string | undefined;
  stdinWritten: string;
}

function makeSyntheticSpawn(records: SpawnRecord[]): typeof Bun.spawn {
  return ((cmd: string[], opts?: { env?: Record<string, string> }): unknown => {
    const codexHome = opts?.env?.["CODEX_HOME"] ?? "";
    const openAiKey = opts?.env?.["OPENAI_API_KEY"];
    const record: SpawnRecord = {
      cmd: [...cmd],
      codexHome,
      openAiKey,
      stdinWritten: "",
    };
    records.push(record);

    if (cmd[1] === "login") {
      return {
        stdin: {
          write(chunk: string) {
            record.stdinWritten += chunk;
            return chunk.length;
          },
          end() {
            if (codexHome) {
              writeFileSync(
                join(codexHome, "auth.json"),
                JSON.stringify({ token: record.stdinWritten }),
                { mode: 0o600 },
              );
            }
            return Promise.resolve();
          },
        },
        stderr: new ReadableStream({
          start(controller) {
            controller.close();
          },
        }),
        exited: Promise.resolve(0),
      };
    }

    // `codex exec ...` reads auth.json from CODEX_HOME to simulate CLI precedence
    const authRaw = existsSync(join(codexHome, "auth.json"))
      ? readFileSync(join(codexHome, "auth.json"), "utf-8")
      : "{}";
    const parsed = JSON.parse(authRaw) as { token?: string };
    const responseText = `account=${parsed.token ?? "none"}`;

    return {
      stdout: new ReadableStream({
        start(controller) {
          controller.enqueue(new TextEncoder().encode(responseText));
          controller.close();
        },
      }),
      stderr: new ReadableStream({
        start(controller) {
          controller.close();
        },
      }),
      exited: Promise.resolve(0),
    };
  }) as unknown as typeof Bun.spawn;
}

const tempDirs: string[] = [];

function makeTempDir(prefix: string): string {
  const dir = mkdtempSync(join(tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  delete process.env["CODEX_HOME"];
  delete process.env["OPENAI_API_KEY"];
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir) rmSync(dir, { recursive: true, force: true });
  }
});

describe("CodexCliAdapter CODEX_HOME isolation (BOFF-17623)", () => {
  it("isolates default CODEX_HOME per instance with 0700 permissions and distinct auth state", async () => {
    const baseA = makeTempDir("codex-profile-a-");
    const baseB = makeTempDir("codex-profile-b-");
    const records: SpawnRecord[] = [];
    const spawnFn = makeSyntheticSpawn(records);

    const adapterA = new CodexCliAdapter(async () => "sk-account-a", {
      dataDir: baseA,
      profileName: "profile-a",
      spawnFn,
    });
    const adapterB = new CodexCliAdapter(async () => "sk-account-b", {
      dataDir: baseB,
      profileName: "profile-b",
      spawnFn,
    });

    try {
      const homeA = adapterA.resolveCodexHome();
      const homeB = adapterB.resolveCodexHome();

      expect(homeA.isExplicit).toBe(false);
      expect(homeB.isExplicit).toBe(false);
      expect(homeA.home).not.toBe(homeB.home);
      expect(homeA.home).not.toBe(join(tmpdir(), "vibe-codex-home"));
      expect(homeB.home).not.toBe(join(tmpdir(), "vibe-codex-home"));

      const resA = await adapterA.sendPrompt("hello from A", {
        name: "s-a",
        agentType: "codex",
      });
      const resB = await adapterB.sendPrompt("hello from B", {
        name: "s-b",
        agentType: "codex",
      });

      expect(resA.content).toBe("account=sk-account-a");
      expect(resB.content).toBe("account=sk-account-b");

      if (process.platform !== "win32") {
        expect(statSync(homeA.home).mode & 0o777).toBe(0o700);
        expect(statSync(homeB.home).mode & 0o777).toBe(0o700);
      }

      // A second call on adapterA reuses its own auth without re-running login
      const loginsBefore = records.filter((r) => r.cmd[1] === "login").length;
      const resA2 = await adapterA.sendPrompt("second from A", {
        name: "s-a",
        agentType: "codex",
      });
      const loginsAfter = records.filter((r) => r.cmd[1] === "login").length;

      expect(resA2.content).toBe("account=sk-account-a");
      expect(loginsAfter).toBe(loginsBefore);
    } finally {
      adapterA.dispose();
      adapterB.dispose();
    }

    expect(existsSync(adapterA.resolveCodexHome().home)).toBe(false);
    expect(existsSync(adapterB.resolveCodexHome().home)).toBe(false);
  });

  it("preserves explicit CODEX_HOME and re-authenticates if another instance overwrites shared state", async () => {
    const sharedHome = makeTempDir("codex-explicit-shared-");
    process.env["CODEX_HOME"] = sharedHome;

    const records: SpawnRecord[] = [];
    const spawnFn = makeSyntheticSpawn(records);

    const adapterA = new CodexCliAdapter(async () => "sk-account-a", {
      profileName: "profile-a",
      spawnFn,
    });
    const adapterB = new CodexCliAdapter(async () => "sk-account-b", {
      profileName: "profile-b",
      spawnFn,
    });

    try {
      expect(adapterA.resolveCodexHome()).toEqual({
        home: sharedHome,
        isExplicit: true,
      });

      // Instance A authenticates and runs with account A
      const firstA = await adapterA.sendPrompt("p1", {
        name: "s-a",
        agentType: "codex",
      });
      expect(firstA.content).toBe("account=sk-account-a");

      // Instance B overwrites the shared CODEX_HOME with account B
      const firstB = await adapterB.sendPrompt("p2", {
        name: "s-b",
        agentType: "codex",
      });
      expect(firstB.content).toBe("account=sk-account-b");

      // Instance A must detect the ownership mismatch and re-authenticate instead of using account B's state
      const secondA = await adapterA.sendPrompt("p3", {
        name: "s-a",
        agentType: "codex",
      });
      expect(secondA.content).toBe("account=sk-account-a");

      const loginCalls = records.filter((r) => r.cmd[1] === "login");
      expect(loginCalls.map((c) => c.stdinWritten)).toEqual([
        "sk-account-a",
        "sk-account-b",
        "sk-account-a",
      ]);
    } finally {
      adapterA.dispose();
      adapterB.dispose();
    }

    // Explicit CODEX_HOME must NOT be deleted on dispose
    expect(existsSync(sharedHome)).toBe(true);
  });

  it("creates distinct provider instances per createPlugin profile context", () => {
    const pluginA = createPlugin({
      name: "alpha",
      dataDir: makeTempDir("codex-p1-"),
    });
    const pluginB = createPlugin({
      name: "beta",
      dataDir: makeTempDir("codex-p2-"),
    });

    expect(pluginA.providers?.ai).not.toBe(pluginB.providers?.ai);
  });
});
