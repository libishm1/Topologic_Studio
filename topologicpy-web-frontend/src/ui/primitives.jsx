/**
 * Small presentational building blocks.
 *
 * Everything the panels need, so no panel reaches for a raw styled div and
 * the spacing/typography stays consistent across the app.
 */
import React, { useId, useState } from "react";
import { splitHint } from "../core/hintText.js";
import { useReveal } from "./reveal.js";

export function Button({
  children,
  variant = "default",
  size = "md",
  block = false,
  busy = false,
  icon = false,
  className = "",
  disabled = false,
  ...rest
}) {
  const classes = [
    "btn",
    variant !== "default" && `btn--${variant}`,
    size !== "md" && `btn--${size}`,
    block && "btn--block",
    icon && "btn--icon",
    className,
  ]
    .filter(Boolean)
    .join(" ");
  // `disabled` is taken out of `rest` and set after it: spread last, a
  // caller's disabled={false} switched a busy button back on.
  return (
    <button type="button" className={classes} {...rest} disabled={busy || disabled} aria-busy={busy || undefined}>
      {busy && <span className="btn__spinner" aria-hidden="true" />}
      {children}
    </button>
  );
}

/**
 * `onIntent`: the pointer or focus came to the button, so a file may follow.
 * With `multiple`, onFile gets the array of the files chosen.
 */
export function FileButton({ accept, onFile, children, variant = "default", disabled, onIntent, multiple = false }) {
  return (
    <label
      className={`btn file-btn${variant !== "default" ? ` btn--${variant}` : ""}${
        disabled ? " btn--disabled" : ""
      }`}
      style={disabled ? { opacity: 0.45, pointerEvents: "none" } : undefined}
      onPointerEnter={onIntent}
    >
      <input
        type="file"
        accept={accept}
        multiple={multiple}
        disabled={disabled}
        onFocus={onIntent}
        onChange={(event) => {
          const files = Array.from(event.target.files || []);
          // Reset so choosing the same file twice still fires a change event.
          event.target.value = "";
          if (files.length) onFile(multiple ? files : files[0]);
        }}
      />
      <span>{children}</span>
    </label>
  );
}

export function Segmented({ value, onChange, options, label, disabled = false }) {
  return (
    <div className="seg" role="group" aria-label={label}>
      {options.map((option) => (
        <button
          key={option.value}
          type="button"
          className="seg__item"
          aria-pressed={value === option.value}
          disabled={disabled}
          onClick={() => onChange(option.value)}
          title={option.hint}
        >
          {option.label}
        </button>
      ))}
    </div>
  );
}

/** The guide's page for a section (public/docs/), named in full: Vite's dev server answers docs/ with the app. */
const guideHref = (page) => `${import.meta.env.BASE_URL}docs/${page}`;

export function Section({ title, badge, children, defaultOpen = true, id, guide }) {
  // Opened from outside when a finished guided run's result is in it (ui/reveal.js).
  const reveal = useReveal();
  const [open, setOpen] = useState(defaultOpen);
  // Opened once per request, as a click would open it; folding it again stays folded.
  const [revealed, setRevealed] = useState(null);
  if (reveal && id && reveal.ids.includes(id) && revealed !== reveal.seq) {
    setRevealed(reveal.seq);
    setOpen(true);
  }
  const bodyId = useId();
  return (
    <section className="section" id={id}>
      <button
        type="button"
        className="section__header"
        aria-expanded={open}
        aria-controls={bodyId}
        onClick={() => setOpen((v) => !v)}
      >
        <svg
          className="section__chevron"
          width="10"
          height="10"
          viewBox="0 0 10 10"
          aria-hidden="true"
        >
          <path d="M3 1l4 4-4 4" fill="none" stroke="currentColor" strokeWidth="1.6" />
        </svg>
        <span>{title}</span>
        {badge !== undefined && badge !== null && (
          <span className="section__badge">{badge}</span>
        )}
      </button>
      {open && (
        <div className="section__body" id={bodyId}>
          {guide && (
            <a className="section__guide" href={guideHref(guide)} target="_blank" rel="noopener">
              In the guide
            </a>
          )}
          {children}
        </div>
      )}
    </section>
  );
}

/** Everything folded opens when the page is driven by the browser checks (tools/browser-test.mjs sets the flag). */
const expandAll = () => typeof window !== "undefined" && window.__studioExpandAll === true;

/** A field's hint: its first sentence, the rest behind "More" (core/hintText.js).
 *  `about` marks static explanatory copy hidden when Explain is off; pass
 *  `about={false}` for live status, error, or dynamic capability messages. */
export function Hint({ children, id, about = true }) {
  const [open, setOpen] = useState(expandAll);
  const className = about ? "field__hint field__hint--about" : "field__hint";
  if (typeof children !== "string") {
    return (
      <p className={className} id={id}>
        {children}
      </p>
    );
  }
  const [first, rest] = splitHint(children);
  return (
    <p className={className} id={id}>
      {rest ? (open ? children : first) : children}
      {rest && (
        <>
          {" "}
          <button type="button" className="hint__toggle" aria-expanded={open} onClick={() => setOpen((v) => !v)}>
            {open ? "Less" : "More"}
          </button>
        </>
      )}
    </p>
  );
}

/** A note folded under a summary line ("How it works"): method notes and sources that need not sit open. */
export function Notes({ summary = "How it works", children }) {
  return (
    <details className="notes field__hint--about" open={expandAll() || undefined}>
      <summary className="notes__summary">{summary}</summary>
      <div className="notes__body field__hint">{children}</div>
    </details>
  );
}

export function Slider({ label, value, min, max, step, onChange, format, hint, hintAbout = true, disabled }) {
  const hintId = useId();
  const display = format ? format(value) : value;
  return (
    <div className="field">
      <div className="field__label">
        <span>{label}</span>
        <span className="field__value">{display}</span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        onChange={(event) => onChange(Number(event.target.value))}
        aria-label={label}
        aria-describedby={hint ? hintId : undefined}
      />
      {hint && <Hint id={hintId} about={hintAbout}>{hint}</Hint>}
    </div>
  );
}

/** Why a typed number is not taken, or null. */
function numberProblem(text, { min, max, optional }) {
  if (text === "") return optional ? null : "Enter a number.";
  const v = Number(text);
  if (!Number.isFinite(v)) return "Enter a number.";
  const range =
    min != null && max != null ? `Enter a number from ${min} to ${max}.` : min != null ? `Enter ${min} or more.` : `Enter ${max} or less.`;
  if ((min != null && v < min) || (max != null && v > max)) return range;
  return null;
}

/**
 * A number input that passes on only values in its range. While a value is
 * typed the field shows the text as typed and says why a value is not taken:
 * clearing a field no longer snaps it back to the default, and a speed of 0
 * or -1 no longer reaches the planner (review m1). Leaving the field shows the
 * value in use again. `optional` fields pass on a blank as null.
 */
export function NumberField({ label, value, onChange, hint, hintAbout = true, min, max, optional = false, ...rest }) {
  const hintId = useId();
  const errorId = useId();
  const [draft, setDraft] = useState(null);
  const problem = draft === null ? null : numberProblem(draft, { min, max, optional });
  const describedBy = [problem && errorId, hint && hintId].filter(Boolean).join(" ") || undefined;
  return (
    <div className="field">
      <div className="field__label">
        <span>{label}</span>
      </div>
      <input
        type="number"
        value={draft ?? value ?? ""}
        min={min}
        max={max}
        onChange={(event) => {
          const text = event.target.value;
          setDraft(text);
          if (!numberProblem(text, { min, max, optional })) onChange(text === "" ? null : Number(text));
        }}
        onBlur={() => setDraft(null)}
        aria-label={label}
        aria-invalid={problem ? true : undefined}
        aria-describedby={describedBy}
        {...rest}
      />
      {problem && (
        <p className="field__error" id={errorId}>
          {problem}
        </p>
      )}
      {hint && <Hint id={hintId} about={hintAbout}>{hint}</Hint>}
    </div>
  );
}

export function SelectField({ label, value, onChange, options, hint, hintAbout = true, disabled = false }) {
  const hintId = useId();
  return (
    <div className="field">
      <div className="field__label">
        <span>{label}</span>
      </div>
      <select
        value={value}
        onChange={(event) => onChange(event.target.value)}
        aria-label={label}
        aria-describedby={hint ? hintId : undefined}
        disabled={disabled}
      >
        {options.map((option) => (
          <option key={option.value} value={option.value} disabled={option.disabled}>
            {option.label}
          </option>
        ))}
      </select>
      {hint && <Hint id={hintId} about={hintAbout}>{hint}</Hint>}
    </div>
  );
}

export function Toggle({ label, checked, onChange, hint, hintAbout = true, disabled, title }) {
  const hintId = useId();
  return (
    <div className="field">
      <label className="toggle" title={title}>
        <input
          type="checkbox"
          role="switch"
          checked={checked}
          disabled={disabled}
          aria-describedby={hint ? hintId : undefined}
          onChange={(event) => onChange(event.target.checked)}
        />
        <span className="toggle__track" aria-hidden="true" />
        <span className="toggle__label">{label}</span>
      </label>
      {hint && <Hint id={hintId} about={hintAbout}>{hint}</Hint>}
    </div>
  );
}

export function Stat({ label, value, warn = false }) {
  return (
    <div className="stat">
      <div className="stat__label">{label}</div>
      <div className={`stat__value${warn ? " stat__value--warn" : ""}`}>{value}</div>
    </div>
  );
}

export function Badge({ children, variant, pulse = false }) {
  return (
    <span className={`badge${variant ? ` badge--${variant}` : ""}`}>
      {variant && (
        <span className={`badge__dot${pulse ? " badge__dot--pulse" : ""}`} aria-hidden="true" />
      )}
      {children}
    </span>
  );
}

export function KeyValue({ entries }) {
  if (!entries?.length) return null;
  return (
    <div className="kv">
      {entries.map(([key, value]) => (
        <React.Fragment key={key}>
          <div className="kv__k">{key}</div>
          <div className="kv__v">{value}</div>
        </React.Fragment>
      ))}
    </div>
  );
}

export function Empty({ children }) {
  return <p className="empty">{children}</p>;
}

// ------------------------------------------------------------- redesign

/**
 * Stroke icons, drawn inline so they take the text colour. Decorative unless
 * a label is given; icon-only buttons carry their own aria-label instead.
 */
const ICON_PATHS = {
  check: <path d="M4 10.5 8 14.5 16 6" />,
  alert: (
    <>
      <path d="M10 3 18 17H2Z" />
      <path d="M10 8.5v4" />
      <circle cx="10" cy="14.8" r="0.5" fill="currentColor" />
    </>
  ),
  info: (
    <>
      <circle cx="10" cy="10" r="7.5" />
      <path d="M10 9v5" />
      <circle cx="10" cy="6.5" r="0.5" fill="currentColor" />
    </>
  ),
  help: (
    <>
      <circle cx="10" cy="10" r="8" />
      <path d="M7.6 7.6a2.5 2.5 0 0 1 4.8.9c0 1.7-2.4 2-2.4 3.5" />
      <circle cx="10" cy="14.6" r="0.5" fill="currentColor" />
    </>
  ),
  sun: (
    <>
      <circle cx="10" cy="10" r="3.5" />
      <path d="M10 2v2M10 16v2M2 10h2M16 10h2M4.3 4.3l1.4 1.4M14.3 14.3l1.4 1.4M4.3 15.7l1.4-1.4M14.3 5.7l1.4-1.4" />
    </>
  ),
  moon: <path d="M16 12.5A6.5 6.5 0 0 1 7.5 4a6.5 6.5 0 1 0 8.5 8.5Z" />,
  panel: (
    <>
      <rect x="2.5" y="3.5" width="15" height="13" rx="2" />
      <path d="M12.5 3.5v13" />
    </>
  ),
  upload: (
    <>
      <path d="M10 13V3M6 7l4-4 4 4" />
      <path d="M3 13v2.5A1.5 1.5 0 0 0 4.5 17h11a1.5 1.5 0 0 0 1.5-1.5V13" />
    </>
  ),
  close: <path d="M5 5l10 10M15 5 5 15" />,
  back: <path d="M16 10H4M9 5l-5 5 5 5" />,
  replay: (
    <>
      <path d="M4.5 7.5A6.5 6.5 0 1 1 3.5 11" />
      <path d="M4.5 3v4.5H9" />
    </>
  ),
  flag: (
    <>
      <path d="M5 17.5V3" />
      <path d="M5 3.5h10l-2.5 4 2.5 4H5" />
    </>
  ),
  book: (
    <>
      <path d="M3 4.5A1.5 1.5 0 0 1 4.5 3H9v14H4.5A1.5 1.5 0 0 1 3 15.5Z" />
      <path d="M17 4.5A1.5 1.5 0 0 0 15.5 3H11v14h4.5a1.5 1.5 0 0 0 1.5-1.5Z" />
    </>
  ),
  sliders: (
    <>
      <path d="M3 6h14M3 10h14M3 14h14" />
      <circle cx="7" cy="6" r="1.7" fill="var(--surface-1)" />
      <circle cx="13" cy="10" r="1.7" fill="var(--surface-1)" />
      <circle cx="9" cy="14" r="1.7" fill="var(--surface-1)" />
    </>
  ),
};

export function Icon({ name, size = 18, label, className }) {
  return (
    <svg
      className={className}
      width={size}
      height={size}
      viewBox="0 0 20 20"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.7"
      strokeLinecap="round"
      strokeLinejoin="round"
      role={label ? "img" : undefined}
      aria-label={label}
      aria-hidden={label ? undefined : "true"}
      focusable="false"
    >
      {ICON_PATHS[name]}
    </svg>
  );
}

/**
 * A message that explains a result, kept beside it rather than in a toast:
 * toasts vanish and cover the model, and these need reading.
 */
export function Notice({ tone = "neutral", children, live = false }) {
  const icon = tone === "warning" ? "alert" : tone === "success" ? "check" : "info";
  return (
    <div className={`notice notice--${tone}`} role={live ? "status" : undefined}>
      <Icon name={icon} size={18} />
      <div>{children}</div>
    </div>
  );
}

/** "Step 1 of 3" over the step's name and one line on what it is for. */
export function StepHeading({ step, of = 3, title, lead }) {
  return (
    <div className="step-heading">
      <p className="step-heading__count">
        Step {step} of {of}
      </p>
      <h2 className="step-heading__title">{title}</h2>
      {lead && <p className="step-heading__lead">{lead}</p>}
    </div>
  );
}

/** Inline tag marking controls revealed only when Research mode is enabled in Settings. */
export function ResearchTag() {
  return <span className="research-tag">research</span>;
}

/** Compact per-step Advanced toggle bar (Bambu Studio style). */
export function TierSwitch({ label = "Advanced", checked, onChange, research = false }) {
  return (
    <div className="tier-switch">
      <label className="toggle tier-switch__toggle">
        <input
          type="checkbox"
          role="switch"
          checked={checked}
          onChange={(event) => onChange(event.target.checked)}
        />
        <span className="toggle__track" aria-hidden="true" />
        <span className="toggle__label">{label}</span>
      </label>
      {research && <ResearchTag />}
    </div>
  );
}

/** Radio buttons as cards, each with a line saying what the choice does. */
export function Choices({ legend, name, value, onChange, options, disabled }) {
  return (
    <fieldset className="choices" disabled={disabled}>
      <legend className="choices__legend">{legend}</legend>
      {options.map((option) => (
        <label className="choice" key={option.value}>
          <input
            type="radio"
            name={name}
            value={option.value}
            checked={value === option.value}
            onChange={() => onChange(option.value)}
          />
          <span>
            <span className="choice__title">{option.label}</span>
            {option.description && <span className="choice__desc">{option.description}</span>}
          </span>
        </label>
      ))}
    </fieldset>
  );
}

/** Settings that most people leave alone, folded under one line. */
export function Disclosure({ summary, children, defaultOpen = false, onToggle = null }) {
  return (
    <details className="disclosure" open={defaultOpen || undefined} onToggle={onToggle ? (e) => onToggle(e.currentTarget.open) : undefined}>
      <summary>{summary}</summary>
      <div className="disclosure__body">{children}</div>
    </details>
  );
}
