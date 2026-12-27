/**
 * A file opened before the 3D viewer has started must wait for it. It used to
 * be dropped with a "try again" message (App.jsx handleFile, openLod1).
 */
import test from "node:test";
import assert from "node:assert/strict";
import { createViewerGate } from "./viewerGate.js";

test("a file opened early waits until the viewer is ready", async () => {
  const gate = createViewerGate();
  let opened = null;
  const pending = gate.wait().then((ok) => {
    opened = ok;
  });
  await new Promise((resolve) => setTimeout(resolve, 5));
  assert.equal(opened, null);
  gate.ready();
  await pending;
  assert.equal(opened, true);
});

test("every file waiting is released, in the order it was opened", async () => {
  const gate = createViewerGate();
  const order = [];
  const waits = ["first", "second"].map((name) => gate.wait().then((ok) => order.push([name, ok])));
  gate.ready();
  await Promise.all(waits);
  assert.deepEqual(order, [["first", true], ["second", true]]);
});

test("a viewer that cannot start releases the file as failed", async () => {
  const gate = createViewerGate();
  const pending = gate.wait();
  gate.fail();
  assert.equal(await pending, false);
  assert.equal(await gate.wait(), false);
});

test("once ready there is no wait, and a later start replaces a failure", async () => {
  const gate = createViewerGate();
  gate.fail();
  gate.ready();
  assert.equal(await gate.wait(), true);
});
