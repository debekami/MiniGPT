import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

const css = await readFile(new URL('./styles.css', import.meta.url), 'utf8');

function rules(selector) {
  const escaped = selector.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const matches = [...css.matchAll(new RegExp(`${escaped}\\s*\\{([^}]*)\\}`, 'g'))];
  assert.ok(matches.length, `missing CSS rule for ${selector}`);
  return matches.map((match) => match[1]);
}

function hasProperty(selector, property) {
  assert.ok(rules(selector).some((declarations) => property.test(declarations)), `${selector} must declare ${property}`);
}

hasProperty('body', /height:\s*100dvh/);
hasProperty('body', /overflow:\s*hidden/);
hasProperty('.studio-shell', /height:\s*100dvh/);
hasProperty('.studio-shell', /overflow:\s*hidden/);
hasProperty('.main-panel', /height:\s*100dvh/);
hasProperty('.main-panel', /overflow:\s*hidden/);
hasProperty('.conversation-area', /min-height:\s*0/);
hasProperty('.conversation-area', /overflow:\s*hidden/);
hasProperty('.message-list', /min-height:\s*0/);
hasProperty('.message-list', /overflow-y:\s*auto/);
hasProperty('.topbar', /flex:\s*0 0/);
hasProperty('.composer-wrap', /flex-shrink:\s*0/);
console.log('✓ fixed app frame and chat-history scroll layout rules');
