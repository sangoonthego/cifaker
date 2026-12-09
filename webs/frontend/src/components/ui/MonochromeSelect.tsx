import React, { useEffect, useId, useRef, useState } from "react";
import { Check, ChevronDown } from "lucide-react";

export interface MonochromeSelectOption {
  value: string;
  label: string;
  meta?: string;
  badge?: string;
  available?: boolean;
}

interface MonochromeSelectProps {
  id?: string;
  labelId?: string;
  value: string;
  options: MonochromeSelectOption[];
  onChange: (value: string) => void;
  placeholder?: string;
  testId?: string;
}

export const MonochromeSelect: React.FC<MonochromeSelectProps> = ({
  id,
  labelId,
  value,
  options,
  onChange,
  placeholder = "Select an option",
  testId,
}) => {
  const [open, setOpen] = useState(false);
  const [highlightedIdx, setHighlightedIdx] = useState<number>(() =>
    Math.max(
      0,
      options.findIndex((o) => o.value === value),
    ),
  );

  const rootRef = useRef<HTMLDivElement | null>(null);
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const listboxId = useId();

  const selectedOption = options.find((o) => o.value === value) ?? options[0];

  useEffect(() => {
    if (!open) return;
    const onPointerDown = (event: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(event.target as Node)) {
        setOpen(false);
      }
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setOpen(false);
        triggerRef.current?.focus();
      }
    };
    document.addEventListener("mousedown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [open]);

  function openMenu() {
    const idx = options.findIndex((o) => o.value === value);
    setHighlightedIdx(idx >= 0 ? idx : 0);
    setOpen(true);
  }

  function handleSelect(optionValue: string) {
    onChange(optionValue);
    setOpen(false);
    triggerRef.current?.focus();
  }

  function handleTriggerKeyDown(event: React.KeyboardEvent<HTMLButtonElement>) {
    if (options.length === 0) return;

    if (event.key === "ArrowDown") {
      event.preventDefault();
      if (!open) {
        openMenu();
      } else {
        setHighlightedIdx((prev) => (prev + 1) % options.length);
      }
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      if (!open) {
        openMenu();
      } else {
        setHighlightedIdx((prev) => (prev - 1 + options.length) % options.length);
      }
    } else if (event.key === "Home" && open) {
      event.preventDefault();
      setHighlightedIdx(0);
    } else if (event.key === "End" && open) {
      event.preventDefault();
      setHighlightedIdx(options.length - 1);
    } else if ((event.key === "Enter" || event.key === " ") && open) {
      event.preventDefault();
      const target = options[highlightedIdx];
      if (target) handleSelect(target.value);
    }
  }

  return (
    <div ref={rootRef} className="relative w-full">
      <button
        ref={triggerRef}
        id={id}
        type="button"
        role="combobox"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={listboxId}
        aria-labelledby={labelId}
        data-testid={testId}
        onClick={() => (open ? setOpen(false) : openMenu())}
        onKeyDown={handleTriggerKeyDown}
        className={[
          "flex w-full cursor-pointer items-center justify-between gap-2.5 rounded-[10px] border px-3.5 py-2.5 text-left transition-all duration-150",
          open
            ? "border-[var(--border-active)] bg-[var(--surface-elevated)] shadow-[0_0_0_1px_rgba(255,255,255,0.10)]"
            : "border-[var(--border)] bg-[var(--surface-inset)] hover:border-[var(--border-highlight)] hover:bg-[var(--surface-elevated)]/70",
        ].join(" ")}
      >
        {selectedOption ? (
          <span className="min-w-0 flex-1">
            <span className="block truncate text-[13.5px] leading-snug font-medium text-[var(--text-primary)]">
              {selectedOption.label}
            </span>
            {selectedOption.meta ? (
              <span className="mt-0.5 block truncate font-mono-tech text-[11px] leading-tight text-[var(--text-muted)]">
                {selectedOption.meta}
              </span>
            ) : null}
          </span>
        ) : (
          <span className="text-[13px] text-[var(--text-muted)]">{placeholder}</span>
        )}

        <span className="flex shrink-0 items-center gap-2">
          {selectedOption?.badge ? (
            <span
              className={[
                "inline-flex items-center gap-1.5 rounded-[6px] border px-2 py-0.5 font-mono-tech text-[10.5px]",
                selectedOption.available
                  ? "border-[var(--border-highlight)] bg-[var(--surface-elevated)] text-[var(--text-primary)]"
                  : "border-[var(--border-subtle)] bg-[var(--surface)] text-[var(--text-muted)]",
              ].join(" ")}
            >
              {selectedOption.available ? (
                <span
                  aria-hidden="true"
                  className="h-1.5 w-1.5 rounded-full bg-[var(--text-primary)]"
                />
              ) : null}
              {selectedOption.badge}
            </span>
          ) : null}

          <ChevronDown
            className={[
              "h-4 w-4 text-[var(--text-secondary)] transition-transform duration-150",
              open ? "rotate-180 text-[var(--text-primary)]" : "",
            ].join(" ")}
          />
        </span>
      </button>

      {open ? (
        <div
          id={listboxId}
          role="listbox"
          aria-labelledby={labelId}
          data-testid={testId ? `${testId}-listbox` : undefined}
          className="animate-fade-in absolute top-full right-0 left-0 z-40 mt-1.5 max-h-[360px] space-y-0.5 overflow-y-auto rounded-[12px] border border-[var(--border-highlight)] p-1.5"
          style={{
            background: "var(--panel-gradient)",
            boxShadow:
              "0 18px 44px rgba(0, 0, 0, 0.56), inset 0 1px 0 rgba(255, 255, 255, 0.06)",
          }}
        >
          {options.map((opt, idx) => {
            const isSelected = opt.value === value;
            const isHighlighted = idx === highlightedIdx;
            return (
              <button
                key={opt.value}
                type="button"
                role="option"
                aria-selected={isSelected}
                onMouseEnter={() => setHighlightedIdx(idx)}
                onClick={() => handleSelect(opt.value)}
                className={[
                  "flex w-full cursor-pointer items-center justify-between gap-3 rounded-[8px] border px-3 py-1.5 text-left transition-colors duration-100",
                  isSelected
                    ? "border-[var(--border)] bg-[var(--surface-elevated)] text-[var(--text-primary)]"
                    : isHighlighted
                      ? "border-transparent bg-[var(--surface-hover)] text-[var(--text-primary)]"
                      : "border-transparent bg-transparent text-[var(--text-body)]",
                ].join(" ")}
              >
                <span className="min-w-0 flex-1">
                  <span
                    className={[
                      "block truncate text-[13px]",
                      isSelected || opt.available
                        ? "font-medium text-[var(--text-primary)]"
                        : "font-normal text-[var(--text-secondary)]",
                    ].join(" ")}
                  >
                    {opt.label}
                  </span>
                  {opt.meta ? (
                    <span className="mt-0.5 block truncate font-mono-tech text-[11px] text-[var(--text-muted)]">
                      {opt.meta}
                    </span>
                  ) : null}
                </span>

                <span className="flex shrink-0 items-center gap-2">
                  {opt.badge ? (
                    <span
                      className={[
                        "inline-flex items-center gap-1.5 rounded-[6px] border px-2 py-0.5 font-mono-tech text-[10.5px]",
                        opt.available
                          ? "border-[var(--border-highlight)] bg-[var(--surface)] text-[var(--text-primary)]"
                          : "border-[var(--border-subtle)] bg-[var(--surface-inset)] text-[var(--text-muted)]",
                      ].join(" ")}
                    >
                      {opt.available ? (
                        <span
                          aria-hidden="true"
                          className="h-1.5 w-1.5 rounded-full bg-[var(--text-primary)]"
                        />
                      ) : null}
                      {opt.badge}
                    </span>
                  ) : null}

                  <span className="flex h-4 w-4 items-center justify-center">
                    {isSelected ? <Check className="h-3.5 w-3.5 text-[var(--text-primary)]" /> : null}
                  </span>
                </span>
              </button>
            );
          })}
        </div>
      ) : null}
    </div>
  );
};
