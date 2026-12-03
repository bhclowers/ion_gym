import { cleanup } from "@testing-library/react";
import { afterEach, beforeEach } from "vitest";

beforeEach(() => {
  try {
    globalThis.localStorage?.clear();
  } catch {
    // a test that replaced the storage with a throwing one restores it itself
  }
});

afterEach(() => {
  cleanup();
});
