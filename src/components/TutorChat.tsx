import React, {useEffect, useRef, useState} from 'react';
import useDocusaurusContext from '@docusaurus/useDocusaurusContext';

// Paste your deployed Google Apps Script Web App (/exec) URL below once to
// auto-connect every student without needing ?endpoint= or manual setup.
const DEFAULT_TUTOR_ENDPOINT =
  'https://script.google.com/macros/s/AKfycbzEvQKOporVzIPx8LAk2B0DvMTJFJaySSeWOkJfeu8fCIsjUPe0WUixI3tfuO64oktS/exec';
const STORAGE_KEY = 'bci_day1_tutor_endpoint_v1';

type UiLang = 'he' | 'en';

interface ChatMessage {
  id: number;
  role: 'user' | 'model';
  text?: string;
  statusLines?: string[];
  loading?: boolean;
}

interface StepResponse {
  ok: boolean;
  status?: 'done' | 'retry_503' | 'all_503' | 'error';
  reply?: string;
  triedIndices?: number[];
  hasMore?: boolean;
  error?: string;
}

const COPY = {
  he: {
    dir: 'rtl' as const,
    title: 'מנחה מעבדה — יום 1 (AI Tutor)',
    subtitle: 'מענה סוקרטי שלב-אחר-שלב · ללא חשיפת פתרונות',
    toggleLang: 'Switch to English',
    reset: 'שיחה חדשה',
    endpointBtn: 'חיבור שרת',
    setupTitle: 'חיבור לכתובת ה-Web App של המנחה (/exec)',
    setupHint:
      'הדביקו כאן את כתובת ה-/exec מ-Google Apps Script (או פתחו את הדף עם ?endpoint=URL).',
    setupPlaceholder: 'https://script.google.com/macros/s/.../exec',
    saveEndpoint: 'שמור והתחבר',
    invalidEndpoint: 'יש להזין כתובת תקינה של Google Apps Script (https://script.google.com/.../exec).',
    greeting:
      'היי! אני מנחה המעבדה של יום 1. באיזו אבן דרך אתם נמצאים, ומה בדקתם על הרכיבים שעל השולחן?',
    placeholder: 'כתבו כאן מה גיליתם או איפה נתקעתם... (Enter לשליחה, Shift+Enter לשורה חדשה)',
    send: 'שלח',
    emptyReply: 'לא התקבלה תשובה מהמנחה.',
    all503: 'כל המודלים עמוסים כרגע בשרת של גוגל (503). נסו שוב בעוד דקה או קראו למרצה.',
    errPrefix: 'שגיאה: ',
    retryLine: (retryCount: number): string => {
      if (retryCount === 1) return 'עומס על השרת של גוגל - אני מנסה מודל אחר!';
      const ordinals: Record<number, string> = {
        2: 'שלישי',
        3: 'רביעי',
        4: 'חמישי',
        5: 'שישי',
      };
      const ord = ordinals[retryCount] || `מס׳ ${retryCount + 1}`;
      return `עומס על השרת של גוגל - אני מנסה מודל ${ord}!`;
    },
  },
  en: {
    dir: 'ltr' as const,
    title: 'Day 1 AI Lab Tutor',
    subtitle: 'Step-by-step Socratic guidance · No full solutions dumped',
    toggleLang: 'עבור לעברית',
    reset: 'New chat',
    endpointBtn: 'Server URL',
    setupTitle: 'Connect Tutor Web App URL (/exec)',
    setupHint:
      'Paste the deployed Google Apps Script /exec URL here (or open this page with ?endpoint=URL).',
    setupPlaceholder: 'https://script.google.com/macros/s/.../exec',
    saveEndpoint: 'Save & Connect',
    invalidEndpoint: 'Please enter a valid Google Apps Script URL (https://script.google.com/.../exec).',
    greeting:
      "Hi! I'm your Day 1 lab tutor. Which milestone are you working on, and what have you observed on the workbench so far?",
    placeholder: 'Write what you observed or where you are stuck... (Enter to send, Shift+Enter for newline)',
    send: 'Send',
    emptyReply: 'No response received from the tutor.',
    all503: 'All Google models are currently overloaded (503). Please try again in a minute or call the instructor.',
    errPrefix: 'Error: ',
    retryLine: (retryCount: number): string => {
      if (retryCount === 1) return "Google's server is busy - trying another model!";
      const ordinals: Record<number, string> = {
        2: 'third',
        3: 'fourth',
        4: 'fifth',
        5: 'sixth',
      };
      const ord = ordinals[retryCount] || `#${retryCount + 1}`;
      return `Google's server is busy - trying a ${ord} model!`;
    },
  },
};

function isValidAppsScriptUrl(value: string): boolean {
  try {
    const u = new URL(value.trim());
    return u.protocol === 'https:' && u.hostname === 'script.google.com';
  } catch {
    return false;
  }
}

export default function TutorChat(): React.ReactElement {
  const {i18n} = useDocusaurusContext();
  const initialLang: UiLang = i18n.currentLocale === 'en' ? 'en' : 'he';

  const [uiLang, setUiLang] = useState<UiLang>(initialLang);
  const [endpoint, setEndpoint] = useState<string>(DEFAULT_TUTOR_ENDPOINT);
  const [endpointInput, setEndpointInput] = useState<string>(DEFAULT_TUTOR_ENDPOINT);
  const [showSetup, setShowSetup] = useState<boolean>(!DEFAULT_TUTOR_ENDPOINT);
  const [endpointError, setEndpointError] = useState<string>('');
  const [messages, setMessages] = useState<ChatMessage[]>([
    {id: 1, role: 'model', text: COPY[initialLang].greeting},
  ]);
  const [input, setInput] = useState<string>('');
  const [busy, setBusy] = useState<boolean>(false);

  const nextIdRef = useRef<number>(2);
  const chatBoxRef = useRef<HTMLDivElement | null>(null);
  const t = COPY[uiLang];

  useEffect(() => {
    if (typeof window === 'undefined') return;
    const params = new URLSearchParams(window.location.search);
    const fromQuery = (params.get('endpoint') || '').trim();
    if (fromQuery && isValidAppsScriptUrl(fromQuery)) {
      window.localStorage.setItem(STORAGE_KEY, fromQuery);
      setEndpoint(fromQuery);
      setEndpointInput(fromQuery);
      setShowSetup(false);
      return;
    }

    if (DEFAULT_TUTOR_ENDPOINT) {
      setEndpoint(DEFAULT_TUTOR_ENDPOINT);
      setEndpointInput(DEFAULT_TUTOR_ENDPOINT);
      setShowSetup(false);
      return;
    }

    const stored = (window.localStorage.getItem(STORAGE_KEY) || '').trim();
    if (stored && isValidAppsScriptUrl(stored)) {
      setEndpoint(stored);
      setEndpointInput(stored);
      setShowSetup(false);
    }
  }, []);

  useEffect(() => {
    if (chatBoxRef.current) {
      chatBoxRef.current.scrollTop = chatBoxRef.current.scrollHeight;
    }
  }, [messages]);

  function toggleLanguage(): void {
    const next: UiLang = uiLang === 'he' ? 'en' : 'he';
    setUiLang(next);
    setMessages((prev) => {
      if (prev.length === 1 && prev[0].role === 'model' && !busy) {
        return [{id: prev[0].id, role: 'model', text: COPY[next].greeting}];
      }
      return prev;
    });
  }

  function resetChat(): void {
    if (busy) return;
    nextIdRef.current += 1;
    setMessages([{id: nextIdRef.current, role: 'model', text: t.greeting}]);
  }

  function saveEndpoint(e: React.FormEvent): void {
    e.preventDefault();
    const cleaned = endpointInput.trim();
    if (!isValidAppsScriptUrl(cleaned)) {
      setEndpointError(t.invalidEndpoint);
      return;
    }
    setEndpointError('');
    if (typeof window !== 'undefined') {
      window.localStorage.setItem(STORAGE_KEY, cleaned);
    }
    setEndpoint(cleaned);
    setShowSetup(false);
  }

  async function callStep(
    historyPayload: Array<{role: 'user' | 'model'; text: string}>,
    triedIndices: number[],
    lang: UiLang
  ): Promise<StepResponse> {
    const resp = await fetch(endpoint, {
      method: 'POST',
      headers: {'Content-Type': 'text/plain;charset=utf-8'},
      body: JSON.stringify({
        action: 'step',
        history: historyPayload,
        triedIndices,
        lang,
      }),
    });
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status}`);
    }
    return (await resp.json()) as StepResponse;
  }

  async function sendMessage(): Promise<void> {
    const trimmed = input.trim();
    if (!trimmed || busy) return;
    if (!endpoint) {
      setShowSetup(true);
      return;
    }

    const activeLang = uiLang;
    const copy = COPY[activeLang];
    const historyPayload = messages
      .filter((m) => typeof m.text === 'string' && m.text.length > 0)
      .slice(-15)
      .map((m) => ({role: m.role, text: m.text as string}));
    historyPayload.push({role: 'user', text: trimmed});

    const userMsgId = nextIdRef.current++;
    const statusMsgId = nextIdRef.current++;

    setInput('');
    setBusy(true);
    setMessages((prev) => [
      ...prev,
      {id: userMsgId, role: 'user', text: trimmed},
      {id: statusMsgId, role: 'model', statusLines: [], loading: true},
    ]);

    try {
      let tried: number[] = [];
      let retryCount = 0;

      while (true) {
        const res = await callStep(historyPayload, tried, activeLang);

        if (res.status === 'done') {
          const reply = res.reply || copy.emptyReply;
          setMessages((prev) =>
            prev.map((m) =>
              m.id === statusMsgId ? {id: m.id, role: 'model', text: reply} : m
            )
          );
          break;
        }

        if (res.status === 'retry_503' && res.hasMore) {
          retryCount += 1;
          const line = copy.retryLine(retryCount);
          tried = res.triedIndices || [];
          setMessages((prev) =>
            prev.map((m) =>
              m.id === statusMsgId
                ? {...m, statusLines: [...(m.statusLines || []), line], loading: true}
                : m
            )
          );
          continue;
        }

        const failLine =
          res.status === 'all_503'
            ? copy.all503
            : copy.errPrefix + (res.error || copy.emptyReply);
        setMessages((prev) =>
          prev.map((m) =>
            m.id === statusMsgId
              ? {
                  ...m,
                  statusLines: [...(m.statusLines || []), failLine],
                  loading: false,
                }
              : m
          )
        );
        break;
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setMessages((prev) =>
        prev.map((m) =>
          m.id === statusMsgId
            ? {
                ...m,
                statusLines: [...(m.statusLines || []), copy.errPrefix + msg],
                loading: false,
              }
            : m
        )
      );
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="tutor-card" dir={t.dir} lang={uiLang}>
      <div className="tutor-header">
        <div>
          <div className="tutor-title">{t.title}</div>
          <div className="tutor-subtitle">{t.subtitle}</div>
        </div>
        <div className="tutor-actions">
          <button
            type="button"
            className="tutor-pill-btn"
            onClick={resetChat}
            disabled={busy}
          >
            {t.reset}
          </button>
          <button
            type="button"
            className="tutor-pill-btn tutor-pill-btn--accent"
            onClick={toggleLanguage}
          >
            {t.toggleLang}
          </button>
          {!DEFAULT_TUTOR_ENDPOINT && (
            <button
              type="button"
              className="tutor-pill-btn"
              onClick={() => setShowSetup((s) => !s)}
            >
              {t.endpointBtn}
            </button>
          )}
        </div>
      </div>

      {showSetup && (
        <form className="tutor-setup" onSubmit={saveEndpoint}>
          <div className="tutor-setup-title">{t.setupTitle}</div>
          <div className="tutor-setup-hint">{t.setupHint}</div>
          <div className="tutor-setup-row">
            <input
              type="url"
              dir="ltr"
              className="tutor-setup-input"
              placeholder={t.setupPlaceholder}
              value={endpointInput}
              onChange={(e) => setEndpointInput(e.target.value)}
            />
            <button type="submit" className="tutor-send-btn">
              {t.saveEndpoint}
            </button>
          </div>
          {endpointError && <div className="tutor-error">{endpointError}</div>}
        </form>
      )}

      <div className="tutor-messages" ref={chatBoxRef}>
        {messages.map((m) => (
          <div
            key={m.id}
            className={`tutor-msg ${m.role === 'user' ? 'tutor-msg--user' : 'tutor-msg--model'}`}
          >
            {m.text && <div className="tutor-msg-text">{m.text}</div>}
            {m.statusLines && m.statusLines.length > 0 && (
              <div className="tutor-status-lines">
                {m.statusLines.map((line, i) => (
                  <div key={i} className="tutor-status-line">
                    {line}
                  </div>
                ))}
              </div>
            )}
            {m.loading && (
              <div className="tutor-jumping-dots" aria-label="Loading">
                <span />
                <span />
                <span />
              </div>
            )}
          </div>
        ))}
      </div>

      <form
        className="tutor-input-row"
        onSubmit={(e) => {
          e.preventDefault();
          void sendMessage();
        }}
      >
        <textarea
          rows={2}
          className="tutor-textarea"
          placeholder={t.placeholder}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault();
              void sendMessage();
            }
          }}
        />
        <button
          type="submit"
          className="tutor-send-btn"
          disabled={busy || !input.trim()}
        >
          {t.send}
        </button>
      </form>
    </div>
  );
}
