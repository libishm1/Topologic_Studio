/**
 * Holds a file opened before the 3D viewer has started.
 *
 * The page and its example buttons are drawn before the viewer engine has
 * loaded. A file chosen in that time waits here and opens once the viewer is
 * ready, instead of being dropped. The caller decides whether its file is
 * still the latest one when the wait ends.
 */
export function createViewerGate() {
  let state = "starting";
  let waiting = [];

  const settle = (next) => {
    state = next;
    const release = waiting;
    waiting = [];
    for (const resolve of release) resolve(next === "ready");
  };

  return {
    /** The viewer has started. */
    ready: () => settle("ready"),
    /** The viewer could not start. */
    fail: () => settle("failed"),
    /** True once the viewer is ready, false if it could not start. */
    wait: () =>
      state === "starting"
        ? new Promise((resolve) => {
            waiting.push(resolve);
          })
        : Promise.resolve(state === "ready"),
  };
}
