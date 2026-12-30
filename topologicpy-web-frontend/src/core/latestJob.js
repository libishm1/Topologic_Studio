/**
 * One job at a time for work that follows its inputs, such as laying out the
 * sprinklers on a graph: asked again with the same inputs it gives the job
 * already running or done, so the panel that shows the layout and the fire run
 * that needs it wait for the same one; asked with others it starts anew, and
 * the older job is no longer the latest, so its late answer is not shown.
 *
 * The work reports its own failures and answers null, which is not kept: the
 * next request tries again.
 */
export function latestJob() {
  let current = null;
  return {
    /**
     * @param {Array} inputs  compared one by one with Object.is
     * @param {(isLatest: () => boolean) => Promise<any>} work
     * @param {boolean} again  start anew even with the same inputs
     * @returns {Promise<any>} the job's answer
     */
    run(inputs, work, { again = false } = {}) {
      if (!again && current && current.inputs.length === inputs.length && current.inputs.every((x, i) => Object.is(x, inputs[i]))) return current.promise;
      const job = { inputs, promise: null };
      current = job;
      const forget = () => {
        if (current === job) current = null;
      };
      job.promise = Promise.resolve(work(() => current === job)).then(
        (answer) => {
          if (answer === null || answer === undefined) forget();
          return answer ?? null;
        },
        (error) => {
          forget();
          throw error;
        },
      );
      return job.promise;
    },
  };
}
