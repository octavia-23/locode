import { useId } from 'react'
import { Box, Check, ChevronRight, Cpu, ShieldCheck, Zap } from 'lucide-react'
import './settings.css'

export type ThemePref = 'system' | 'light' | 'dark'

const themes = [
  { value: 'system', label: 'System' },
  { value: 'light', label: 'Light' },
  { value: 'dark', label: 'Dark' },
] as const

export default function SettingsPanel({
  busy, fast, auto, theme, focus, onModels, onEngine, onFast, onTheme, onAuto,
}: {
  busy: boolean
  fast: boolean
  auto: boolean
  theme: ThemePref
  focus: '' | 'Models' | 'Model settings'
  onModels: () => void
  onEngine: () => void
  onFast: () => void
  onTheme: (theme: ThemePref) => void
  onAuto: (auto: boolean) => void
}) {
  const id = useId()

  return (
    <div className="settingsPanel">
      <section aria-labelledby={id + '-inference'}>
        <h3 id={id + '-inference'}>Models and inference</h3>
        <div className="settingsLinks">
          <button type="button" disabled={busy} data-dialog-focus={focus === 'Models' && !busy ? '' : undefined} onClick={onModels}>
            <Box aria-hidden="true" />
            <span><strong>Models</strong><small>Browse and load models</small></span>
            <ChevronRight aria-hidden="true" />
          </button>
          <button type="button" disabled={busy} data-dialog-focus={focus === 'Model settings' && !busy ? '' : undefined} onClick={onEngine}>
            <Cpu aria-hidden="true" />
            <span><strong>Inference engine</strong><small>Configure the backend</small></span>
            <ChevronRight aria-hidden="true" />
          </button>
        </div>
        <div className="settingsSwitchRow">
          <div>
            <strong>Fast mode</strong>
            <small id={id + '-fast'}>Shorter instructions and no thinking for local GGUF models.</small>
          </div>
          <button
            className="settingsSwitch"
            type="button"
            role="switch"
            aria-label="Fast mode"
            aria-describedby={id + '-fast'}
            aria-checked={fast}
            disabled={busy}
            onClick={onFast}
          >
            <span aria-hidden="true" />
          </button>
        </div>
      </section>

      <fieldset className="settingsChoices">
        <legend>Appearance</legend>
        <div className="settingsThemes">
          {themes.map(({ value, label }) => (
            <label key={value} className="settingsChoice">
              <input type="radio" name={id + '-theme'} checked={theme === value} onChange={() => onTheme(value)} />
              <span className="settingsChoiceCard">
                <span className={'settingsThemePreview ' + value} aria-hidden="true">
                  <span />
                  <span />
                </span>
                <span className="settingsChoiceLabel">{label}<Check size={14} aria-hidden="true" /></span>
              </span>
            </label>
          ))}
        </div>
      </fieldset>

      <fieldset className="settingsChoices" disabled={busy} aria-describedby={id + '-approvals'}>
        <legend>Tool approvals</legend>
        <div className="settingsApprovals">
          {([false, true] as const).map((value) => {
            const Icon = value ? Zap : ShieldCheck
            return (
              <label key={String(value)} className="settingsChoice">
                <input type="radio" name={id + '-approval'} checked={auto === value} onChange={() => onAuto(value)} />
                <span className="settingsChoiceCard settingsChoiceLabel">
                  <Icon size={15} aria-hidden="true" />
                  {value ? 'Auto approve' : 'Ask first'}
                  <Check size={14} aria-hidden="true" />
                </span>
              </label>
            )
          })}
        </div>
        <p id={id + '-approvals'} className="settingsNote">
          Auto approve lets tools run without prompting in this chat. Automatic verification can run project scripts. Open only projects you trust.
        </p>
      </fieldset>
    </div>
  )
}
