import React, {useEffect, useState} from 'react';
import CodeBlock from '@theme/CodeBlock';

const REPO_BASE = 'https://github.com/urikorisky/BIU_BCI_Workshop_2026_StudentResources/blob/main';
const RAW_BASE = 'https://raw.githubusercontent.com/urikorisky/BIU_BCI_Workshop_2026_StudentResources/main';

export interface GitHubCodeViewerProps {
  /** Path relative to repository root, e.g. "Scripts/PushButton_Read/PushButton_Read.ino" */
  path: string;
  /** Prism language identifier, e.g. "cpp" or "python" */
  language?: string;
  /** Optional display title */
  title?: string;
  /** Whether the code viewer starts expanded (default: false) */
  defaultOpen?: boolean;
}

export default function GitHubCodeViewer({
  path,
  language,
  title,
  defaultOpen = false,
}: GitHubCodeViewerProps): React.ReactElement {
  const [isOpen, setIsOpen] = useState(defaultOpen);
  const [code, setCode] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const encodedPath = path.split('/').map(encodeURIComponent).join('/');
  const githubUrl = `${REPO_BASE}/${encodedPath}`;
  const rawUrl = `${RAW_BASE}/${encodedPath}`;

  const inferredLang =
    language ??
    (path.endsWith('.ino') || path.endsWith('.cpp') || path.endsWith('.h')
      ? 'cpp'
      : path.endsWith('.py')
        ? 'python'
        : 'text');

  useEffect(() => {
    if (!isOpen || code !== null || loading) {
      return;
    }
    let cancelled = false;
    setLoading(true);
    setError(null);

    fetch(rawUrl)
      .then((res) => {
        if (!res.ok) {
          throw new Error(`HTTP ${res.status}`);
        }
        return res.text();
      })
      .then((text) => {
        if (!cancelled) {
          setCode(text);
          setLoading(false);
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Failed to load file');
          setLoading(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [isOpen, code, loading, rawUrl]);

  return (
    <div
      dir="ltr"
      style={{
        border: '1px solid var(--ifm-color-emphasis-300)',
        borderRadius: '8px',
        marginBottom: '1rem',
        overflow: 'hidden',
        backgroundColor: 'var(--ifm-background-surface-color)',
      }}>
      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: '0.5rem',
          padding: '0.6rem 0.9rem',
          backgroundColor: 'var(--ifm-color-emphasis-100)',
          borderBottom: isOpen ? '1px solid var(--ifm-color-emphasis-300)' : 'none',
        }}>
        <div style={{display: 'flex', alignItems: 'center', gap: '0.5rem', minWidth: 0}}>
          <strong style={{fontSize: '0.95rem'}}>{title ?? path.split('/').pop()}</strong>
          <code style={{fontSize: '0.78rem', opacity: 0.8, wordBreak: 'break-all'}}>{path}</code>
        </div>

        <div style={{display: 'flex', alignItems: 'center', gap: '0.5rem', flexShrink: 0}}>
          <button
            type="button"
            onClick={() => setIsOpen((prev) => !prev)}
            style={{
              cursor: 'pointer',
              padding: '0.25rem 0.65rem',
              borderRadius: '6px',
              border: '1px solid var(--ifm-color-primary)',
              backgroundColor: isOpen ? 'var(--ifm-color-primary)' : 'transparent',
              color: isOpen ? '#fff' : 'var(--ifm-color-primary)',
              fontSize: '0.82rem',
              fontWeight: 600,
            }}>
            {isOpen ? 'Hide Code' : 'View Code'}
          </button>
          <a
            href={githubUrl}
            target="_blank"
            rel="noopener noreferrer"
            style={{fontSize: '0.82rem', fontWeight: 500}}>
            GitHub ↗
          </a>
          <a
            href={rawUrl}
            target="_blank"
            rel="noopener noreferrer"
            style={{fontSize: '0.82rem', fontWeight: 500}}>
            Raw ↗
          </a>
        </div>
      </div>

      {isOpen && (
        <div style={{padding: 0}}>
          {loading && (
            <div style={{padding: '0.8rem 1rem', fontSize: '0.9rem', opacity: 0.8}}>
              Loading from GitHub...
            </div>
          )}
          {error && (
            <div style={{padding: '0.8rem 1rem', fontSize: '0.9rem', color: 'var(--ifm-color-danger)'}}>
              Could not load preview ({error}). Use the GitHub or Raw link above.
            </div>
          )}
          {code !== null && (
            <div style={{margin: 0}}>
              <CodeBlock language={inferredLang} showLineNumbers>
                {code}
              </CodeBlock>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
