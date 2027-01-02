/**
 * What the page says about the optional server: a file it would not take, an
 * error of its own, and a cross-check where only one graph has a route.
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import { ApiError, api, fitsServer } from "../lib/api.js";
import { crossCheckRoute } from "./crossCheckWords.js";

const MB = 1048576;

test("a file over the server's limit is refused before it is sent, with both sizes", () => {
  assert.doesNotThrow(() => fitsServer(15 * MB, 15, ""));
  assert.throws(
    () => fitsServer(27.3 * MB, 15, "Open IFC has no such limit: it runs in the browser."),
    (error) => error instanceof ApiError && error.kind === "http"
      && error.message === "This is 27.3 MB to send, and the server reads at most 15 MB. Open IFC has no such limit: it runs in the browser.",
  );
  // Just over does not read as "15.0 MB, at most 15 MB".
  assert.throws(() => fitsServer(15 * MB + 1, 15, ""), /This is 15\.1 MB/);
});

test("a text is measured as it is sent, where an Arabic letter takes two bytes", () => {
  assert.doesNotThrow(() => fitsServer("a".repeat(MB), 1, ""));
  assert.throws(() => fitsServer("\u0628".repeat(0.6 * MB), 1, ""), /This is 1\.2 MB/);
});

test("a server that names no limit is asked as it is", () => {
  for (const most of [undefined, null, 0]) assert.doesNotThrow(() => fitsServer(900 * MB, most, ""));
});

test("a server error that can be read keeps the server online and is shown in words", async (t) => {
  t.mock.method(globalThis, "fetch", async () =>
    new Response(JSON.stringify({ detail: "The server could not process this request." }), { status: 500 }));
  await assert.rejects(api.findPath({}), (error) =>
    error.kind === "http" && error.message === "The server could not process this request.");
});

test("the cross-check says it when only TopologicPy's graph has a route", () => {
  assert.equal(
    crossCheckRoute({ found: true, studio_length: null, navigation_length: 14.666, ratio: null }),
    "ours: no route · its 14.7 m",
  );
  assert.equal(
    crossCheckRoute({ found: true, studio_length: 12.04, navigation_length: 12.5, ratio: 1.0382 }),
    "ours 12.0 m · its 12.5 m (1.04x)",
  );
  assert.equal(crossCheckRoute({ found: true, studio_length: 0, navigation_length: 0, ratio: null }), "ours 0.0 m · its 0.0 m");
  assert.equal(crossCheckRoute({ found: false, studio_length: 3, navigation_length: null }), "no route on its graph");
});
