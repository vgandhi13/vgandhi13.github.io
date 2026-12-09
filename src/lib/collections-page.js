import { renderEntries, renderNotes, renderGroupedNotes, renderTaggedEntries, renderShuffled, tabContent } from './collection-content.js';

// Tabs and panels are built from private settings after authenticated loading,
// so the public page and this script never name a collection.
(() => {
  const root = document.getElementById('collections');
  const bar = root && root.querySelector('.collection-tabs');
  if (!bar) return;
  const panelHost = root.querySelector('.collection-panels');
  let tabs = [];
  let panels = [];
  let aliases = {};
  const picker = root.querySelector('.collection-picker');
  const lock = root.querySelector('.collection-lock');
  const dialog = root.querySelector('.collection-dialog');
  const form = dialog.querySelector('form');
  const password = dialog.querySelector('[name="password"]');
  const email = dialog.querySelector('[name="email"]');
  const passkeySignIn = dialog.querySelector('[data-passkey-signin]');
  const account = root.querySelector('.collection-account');
  const passkeyRegister = root.querySelector('[data-passkey-register]');
  const passkeyStatus = root.querySelector('[data-passkey-status]');
  const passkeysAvailable = root.dataset.passkeys === 'true' && Boolean(globalThis.PublicKeyCredential) && isSecureContext;
  const devSessionKey = import.meta.env.DEV && ['localhost', '127.0.0.1', '[::1]'].includes(location.hostname)
    ? `collections-dev-session:${root.dataset.supabaseUrl}` : null;
  const readDevSession = () => {
    if (!devSessionKey) return null;
    try { return JSON.parse(sessionStorage.getItem(devSessionKey)); } catch { return null; }
  };
  const saveDevSession = session => {
    if (!devSessionKey) return;
    try {
      if (session) {
        const { access_token, refresh_token } = session;
        sessionStorage.setItem(devSessionKey, JSON.stringify({ access_token, refresh_token }));
      } else sessionStorage.removeItem(devSessionKey);
    } catch { /* Sign-in still works if storage is unavailable. */ }
  };
  if (passkeySignIn) passkeySignIn.hidden = !passkeysAvailable;
  let activeClient;
  let pendingController;
  let registerController;
  let stopWatching;
  let stopSavingSession;
  let renderedContent;
  const releaseClient = (client, options) => {
    if (client) void import('./supabase-collections.js').then(({ closeCollectionsClient }) => closeCollectionsClient(client, options)).catch(() => {});
  };
  const error = dialog.querySelector('.collection-unlock-error');
  const submit = form.querySelector('[type="submit"]');
  const contentOf = panel => panel.querySelector('[data-private-content]');
  let unlocked = false;
  let unlocking = false;
  let attempt = 0;

  const select = (panelId, focus) => {
    const target = panels.find((panel) => panel.id === panelId);
    if (!target || !unlocked) return;
    for (const tab of tabs) {
      const on = tab.dataset.target === panelId;
      tab.setAttribute('aria-selected', String(on));
      tab.tabIndex = on ? 0 : -1;
      if (on) {
        if (focus) tab.focus({ preventScroll: true });
        const tabRect = tab.getBoundingClientRect();
        const barRect = bar.getBoundingClientRect();
        if (tabRect.left < barRect.left) bar.scrollLeft += tabRect.left - barRect.left;
        else if (tabRect.right > barRect.right) bar.scrollLeft += tabRect.right - barRect.right;
      }
    }
    for (const panel of panels) panel.hidden = panel.id !== panelId;
  };

  bar.addEventListener('click', event => {
    const tab = event.target.closest('.collection-tab');
    if (tab) select(tab.dataset.target);
  });
  bar.addEventListener('keydown', (event) => {
    const tab = event.target.closest('.collection-tab');
    const step = event.key === 'ArrowRight' ? 1 : event.key === 'ArrowLeft' ? -1 : 0;
    if (!tab || (!step && event.key !== 'Home' && event.key !== 'End')) return;
    event.preventDefault();
    const index = tabs.indexOf(tab);
    const next = event.key === 'Home' ? tabs[0] : event.key === 'End' ? tabs.at(-1) :
      tabs[(index + step + tabs.length) % tabs.length];
    select(next.dataset.target, true);
  });

  // Element ids use a colon, which entry slugs cannot contain, so a panel can
  // never collide with an entry's share link.
  const syncPanels = defs => {
    const oldPanels = new Map(panels.map(panel => [panel.dataset.tab, panel]));
    const oldTabs = new Map(tabs.map(tab => [tab.dataset.target, tab]));
    const nextPanels = [];
    const nextTabs = [];
    for (const def of defs) {
      const panelId = 'collection-panel:' + def.id;
      let panel = oldPanels.get(def.id);
      let tab = oldTabs.get(panelId);
      if (!panel) {
        panel = document.createElement('section');
        panel.className = 'collection-panel';
        panel.id = panelId;
        panel.dataset.tab = def.id;
        panel.setAttribute('role', 'tabpanel');
        panel.setAttribute('aria-labelledby', 'collection-tab:' + def.id);
        panel.hidden = true;
        const heading = document.createElement('h2');
        heading.className = 'collection-heading';
        const content = document.createElement('div');
        content.dataset.privateContent = '';
        panel.append(heading, content);
        tab = document.createElement('button');
        tab.type = 'button';
        tab.className = 'collection-tab';
        tab.id = 'collection-tab:' + def.id;
        tab.setAttribute('role', 'tab');
        tab.setAttribute('aria-controls', panelId);
        tab.setAttribute('aria-selected', 'false');
        tab.tabIndex = -1;
        tab.dataset.target = panelId;
      }
      panel.querySelector('.collection-heading').textContent = def.label;
      tab.textContent = def.label;
      oldPanels.delete(def.id);
      nextPanels.push(panel);
      nextTabs.push(tab);
    }
    for (const panel of oldPanels.values()) {
      for (const share of panel.querySelectorAll('.share')) clearTimeout(share.resetTimer);
    }
    bar.replaceChildren(...nextTabs);
    panelHost.replaceChildren(...nextPanels);
    tabs = nextTabs;
    panels = nextPanels;
    if (unlocked) {
      lock.setAttribute('aria-controls', panels.map(panel => panel.id).join(' '));
      if (!panels.some(panel => !panel.hidden)) select(panels[0].id);
    }
  };

  root.classList.add('is-interactive');
  picker.hidden = true;

  // A shared link points at one entry, which may sit in the panel that is not
  // open. Resolve the hash to its panel first; collection-key hashes open panels
  // directly, and the build refuses an entry slug that would collide with one.
  const hashEntry = () => {
    try { return decodeURIComponent(location.hash.slice(1)); } catch { return ''; }
  };
  // Old fragments (renamed or merged tabs) resolve through private aliases.
  const hashPanel = () => {
    const entry = hashEntry();
    if (!entry) return null;
    const tab = Object.hasOwn(aliases, entry) ? aliases[entry].tab : entry;
    return panels.find((panel) => panel.dataset.tab === tab) ||
      document.getElementById(entry)?.closest('.collection-panel');
  };
  const openHashPanel = () => {
    const target = hashPanel();
    if (panels.length) select(target ? target.id : panels[0].id);
  };
  const jumpToEntry = () => {
    const alias = Object.hasOwn(aliases, hashEntry()) ? aliases[hashEntry()] : null;
    if (alias?.filter) {
      const panel = panels.find(panel => panel.dataset.tab === alias.tab);
      [...(panel?.querySelectorAll('.tag-filter[aria-pressed="false"]') ?? [])]
        .find(button => button.dataset.tag === alias.filter)?.click();
    }
    const entry = document.getElementById(hashEntry());
    if (entry?.hidden && entry.closest('.tag-list')) {
      entry.closest('.tag-list').querySelector('.tag-filter[data-tag=""]').click();
    }
    if (entry?.closest('.disclosure-group')?.hidden) {
      entry.closest('.disclosure-groups').querySelector('[data-group=""]').click();
    }
    if (entry?.closest('.collection-panel')?.hidden === false) {
      if (entry.matches('.disclosure')) entry.open = true;
      entry.querySelector('.entry-read-more[aria-expanded="false"]')?.click();
      entry.scrollIntoView({ block: 'center' });
    }
  };
  openHashPanel();

  // Only authorized content is mounted. Relocking also clears any saved dev session.
  const clearError = () => {
    error.hidden = true;
    error.textContent = '';
    password.removeAttribute('aria-invalid');
    email?.removeAttribute('aria-invalid');
  };
  const setBusy = (busy) => {
    unlocking = busy;
    form.setAttribute('aria-busy', String(busy));
    password.readOnly = busy;
    if (email) email.readOnly = busy;
    submit.disabled = busy;
    if (passkeySignIn) passkeySignIn.disabled = busy;
    submit.textContent = busy ? 'Signing in…' : 'Sign in';
  };
  const clearPrivate = ({ keepDevSession = false } = {}) => {
    stopWatching?.();
    stopWatching = undefined;
    stopSavingSession?.();
    stopSavingSession = undefined;
    if (!keepDevSession) saveDevSession(null);
    renderedContent = undefined;
    aliases = {};
    document.dispatchEvent(new Event('collections:lock'));
    registerController?.abort();
    if (account) account.hidden = true;
    if (passkeyRegister) passkeyRegister.disabled = false;
    if (passkeyStatus) { passkeyStatus.textContent = ''; passkeyStatus.hidden = true; }
    for (const share of panelHost.querySelectorAll('.share')) clearTimeout(share.resetTimer);
    bar.replaceChildren();
    panelHost.replaceChildren();
    tabs = [];
    panels = [];
  };
  lock.addEventListener('click', () => {
    if (!unlocked) {
      form.reset();
      clearError();
      dialog.showModal();
      return;
    }
    unlocked = false;
    pendingController?.abort();
    releaseClient(activeClient);
    activeClient = undefined;
    picker.hidden = true;
    clearPrivate();
    // Every fragment on this page points at private content.
    if (location.hash) window.history.replaceState(null, '', location.pathname + location.search);
    lock.setAttribute('aria-label', 'Unlock private collections');
    lock.setAttribute('title', 'Unlock private collections');
    lock.setAttribute('aria-haspopup', 'dialog');
    lock.setAttribute('aria-controls', dialog.id);
    lock.hidden = true;
    document.getElementById('collections-title').focus({ preventScroll: true });
  });
  document.getElementById('collections-title').addEventListener('click', () => {
    if (dialog.open) return;
    lock.click();
  });
  const renderTab = (def, collections) => {
    const { entries, notes } = tabContent(def, collections);
    const fragment = document.createDocumentFragment();
    if (def.filters) {
      fragment.append(renderTaggedEntries(entries, def.filters.categories ?? [], def.label.toLowerCase(), {
        multiple: def.filters.multiple ?? true, descriptions: def.filters.descriptions ?? {},
      }));
    } else if (entries.length || !notes.length) {
      fragment.append(def.shuffle ? renderShuffled(entries) : renderEntries(entries));
    }
    if (def.notes) fragment.append(def.noteFilters ? renderGroupedNotes(notes, def.noteFilters.categories ?? []) : renderNotes(notes));
    if (def.description) {
      const description = document.createElement('p');
      description.className = 'collection-description';
      description.textContent = def.description;
      fragment.prepend(description);
    }
    return fragment;
  };
  const mountContent = content => {
    const defs = content.settings.tabs;
    const old = new Map(panels.map(panel => {
      const container = contentOf(panel);
      return [panel.dataset.tab, {
        nodes: [...container.childNodes],
        filters: [...container.querySelectorAll('.tag-filter[aria-pressed="true"]')]
          .map(button => ({ tag: button.dataset.tag, group: button.dataset.group })),
        open: [...container.querySelectorAll('details[open]')].map(node => node.id),
        expanded: [...container.querySelectorAll('.entry-read-more[aria-expanded="true"]')].map(node => node.getAttribute('aria-controls')),
      }];
    }));
    const active = document.activeElement;
    const activeId = active?.id;
    const activeTag = active?.dataset.tag;
    const activeGroup = active?.dataset.group;
    const activeTab = active?.closest('.collection-panel')?.dataset.tab;
    const activeEntryId = active?.closest('li[id], details[id]')?.id;
    const activeControl = active?.matches('.entry-read-more') ? '.entry-read-more' :
      active?.matches('.share') ? '.share' : active?.matches('summary') ? 'summary' : null;
    const currentPanel = panels.find(panel => !panel.hidden);
    const anchor = [...(currentPanel?.querySelectorAll('li[id], details[id]') ?? [])]
      .find(node => node.getBoundingClientRect().bottom > 0);
    const anchorId = anchor?.id;
    const anchorTop = anchor?.getBoundingClientRect().top;
    const scrollY = window.scrollY;
    const next = Object.fromEntries(defs.map(def => [def.id, JSON.stringify([def, tabContent(def, content.collections)])]));
    for (const panel of panels) contentOf(panel).replaceChildren();
    let rendered;
    try {
      // Render all before mounting any: an invalid collection fails closed.
      rendered = defs.map(def => [def.id, renderTab(def, content.collections)]);
    } catch (failure) {
      for (const panel of panels) contentOf(panel).replaceChildren(...old.get(panel.dataset.tab).nodes);
      throw failure;
    }
    aliases = content.settings.aliases ?? {};
    syncPanels(defs);
    for (const [id, fragment] of rendered) {
      const panel = panels.find(panel => panel.dataset.tab === id);
      const state = old.get(id);
      const container = contentOf(panel);
      if (state && renderedContent?.[id] === next[id]) {
        container.replaceChildren(...state.nodes);
        continue;
      }
      container.replaceChildren(fragment);
      if (!state) continue;
      for (const share of state.nodes.flatMap(node => [...(node.querySelectorAll?.('.share') ?? [])])) clearTimeout(share.resetTimer);
      for (const { tag, group } of state.filters) {
        const button = [...container.querySelectorAll('.tag-filter')]
          .find(button => tag ? button.dataset.tag === tag : group ? button.dataset.group === group : false);
        button?.click();
      }
      for (const id of state.open) {
        const details = document.getElementById(id);
        if (details?.matches('details')) details.open = true;
      }
      for (const id of state.expanded) {
        const button = [...container.querySelectorAll('.entry-read-more')].find(button => button.getAttribute('aria-controls') === id);
        if (button?.getAttribute('aria-expanded') === 'false') button.click();
      }
    }
    renderedContent = next;
    if (activeTab && document.activeElement !== active) {
      const panel = panels.find(panel => panel.dataset.tab === activeTab);
      const target = activeId ? document.getElementById(activeId) : activeEntryId && activeControl ?
        document.getElementById(activeEntryId)?.querySelector(activeControl) : [...(panel?.querySelectorAll('button') ?? [])].find(button =>
        activeTag !== undefined ? button.dataset.tag === activeTag : activeGroup !== undefined && button.dataset.group === activeGroup);
      target?.focus({ preventScroll: true });
    }
    if (unlocked) {
      const newAnchor = anchorId && document.getElementById(anchorId);
      window.scrollTo({ top: newAnchor ? scrollY + newAnchor.getBoundingClientRect().top - anchorTop : scrollY, behavior: 'instant' });
    }
  };
  const signIn = async (method = 'password', savedSession) => {
    if (unlocking) return;
    const request = ++attempt;
    const controller = new AbortController();
    pendingController = controller;
    let candidate;
    let keepDevSession = false;
    let stage = 'code';
    const passphrase = password.value;
    const address = email?.value.trim();
    password.value = '';
    clearError();
    setBusy(true);
    try {
      const { createCollectionsClient, loadCollections, watchCollections } = await import('./supabase-collections.js');
      if (controller.signal.aborted) return;
      stage = 'sign-in';
      candidate = createCollectionsClient(root.dataset.supabaseUrl, root.dataset.supabaseKey, { autoRefreshToken: Boolean(devSessionKey) });
      const { data, error: authError } = savedSession ? await candidate.auth.setSession(savedSession) : method === 'passkey' ?
        await candidate.auth.signInWithPasskey({ options: { signal: controller.signal } }) :
        await candidate.auth.signInWithPassword({ email: address, password: passphrase });
      if (authError) throw authError;
      controller.signal.throwIfAborted();
      // A restore may rotate the refresh token before the private data request.
      if (savedSession && data.session) saveDevSession(data.session);
      stage = 'data';
      const content = await loadCollections(candidate, controller.signal);
      if (request !== attempt || !dialog.open) return;
      stage = 'display';
      mountContent(content);
      if (data.session) saveDevSession(data.session);
      activeClient = candidate;
      candidate = undefined;
      unlocked = true;
      if (account) account.hidden = !passkeysAvailable;
      document.dispatchEvent(new CustomEvent('collections:unlock', { detail: content.settings.hourglass }));
      picker.hidden = false;
      dialog.close();
      lock.setAttribute('aria-label', 'Lock private collections');
      lock.setAttribute('title', 'Lock private collections');
      lock.removeAttribute('aria-haspopup');
      lock.setAttribute('aria-controls', panels.map(panel => panel.id).join(' '));
      lock.hidden = false;
      const target = hashPanel();
      select(target ? target.id : panels[0].id, true);
      jumpToEntry();
      const client = activeClient;
      if (devSessionKey) {
        const { data: { subscription } } = client.auth.onAuthStateChange((event, session) => {
          if (activeClient === client && session && ['INITIAL_SESSION', 'TOKEN_REFRESHED'].includes(event)) saveDevSession(session);
        });
        stopSavingSession = () => subscription.unsubscribe();
      }
      stopWatching = watchCollections(client, fresh => {
        if (!unlocked || activeClient !== client) return;
        mountContent(fresh);
        document.dispatchEvent(new CustomEvent('collections:unlock', { detail: fresh.settings.hourglass }));
      }, () => {
        if (unlocked && activeClient === client) lock.click();
      });
    } catch (failure) {
      if (request !== attempt || !dialog.open) return;
      const rejected = [401, 403].includes(failure.status) || [
        'bad_jwt', 'invalid_jwt', 'session_not_found', 'session_expired', 'refresh_token_not_found',
        'refresh_token_already_used', 'PGRST301', 'PGRST302', 'PGRST303',
      ].includes(failure.code);
      keepDevSession = Boolean(savedSession) && !rejected;
      clearPrivate({ keepDevSession });
      if (savedSession) {
        if (keepDevSession) {
          error.textContent = 'Your saved session could not be restored. Reload to retry or sign in again.';
          error.hidden = false;
        }
        return;
      }
      error.textContent = failure.code === 'invalid_credentials' ? 'Incorrect email or password. Try again.' :
        failure.code === 'email_not_confirmed' ? 'Confirm your email before signing in.' :
        method === 'passkey' ? 'Passkey sign-in did not complete. Try again or use your password.' :
        stage === 'code' ? 'The login code could not load. Reload this page and try again.' :
        stage === 'sign-in' ? 'Sign-in could not complete in this browser. Check your connection and try again.' :
        stage === 'data' ? 'Signed in, but your collections could not load. Check your connection and account access, then try again.' :
        'Signed in, but this browser could not display your collections. Try reloading the page.';
      error.hidden = false;
      if (failure.code === 'invalid_credentials') password.setAttribute('aria-invalid', 'true');
      password.focus();
    } finally {
      releaseClient(candidate, { signOut: !keepDevSession });
      if (request === attempt) setBusy(false);
    }
  };
  form.addEventListener('submit', event => { event.preventDefault(); void signIn(); });
  passkeySignIn?.addEventListener('click', () => void signIn('passkey'));
  passkeyRegister?.addEventListener('click', async () => {
    if (!unlocked || !activeClient || passkeyRegister.disabled) return;
    const client = activeClient;
    const controller = new AbortController();
    registerController = controller;
    passkeyRegister.disabled = true;
    passkeyStatus.textContent = '';
    passkeyStatus.hidden = true;
    try {
      const { error } = await client.auth.registerPasskey({ options: { signal: controller.signal } });
      if (error) throw error;
      if (!unlocked || activeClient !== client || controller.signal.aborted) return;
      passkeyStatus.textContent = 'Passkey added. You can use it the next time you sign in.';
    } catch {
      if (!unlocked || activeClient !== client || controller.signal.aborted) return;
      passkeyStatus.textContent = 'Passkey setup did not complete. Sign in with your password again and retry.';
    } finally {
      if (unlocked && activeClient === client && !controller.signal.aborted) {
        passkeyRegister.disabled = false;
        passkeyStatus.hidden = false;
      }
    }
  });
  email?.addEventListener('input', clearError);
  password.addEventListener('input', clearError);
  dialog.querySelector('[data-unlock-cancel]').addEventListener('click', () => dialog.close());
  dialog.addEventListener('close', () => {
    attempt++;
    pendingController?.abort();
    if (!unlocked) saveDevSession(null);
    setBusy(false);
    form.reset();
    clearError();
  });

  // Resolve shared links after loading and for subsequent hash changes.
  if (document.readyState === 'loading') addEventListener('DOMContentLoaded', jumpToEntry);
  else jumpToEntry();
  addEventListener('hashchange', () => {
    openHashPanel();
    jumpToEntry();
  });
  // Entering Collections from the footer or a shared link goes straight to login.
  lock.click();
  const savedSession = readDevSession();
  if (savedSession?.access_token && savedSession.refresh_token) void signIn('restore', savedSession);
})();

// Share controls copy an absolute link. They stay real anchors, so with no JS
// (or no clipboard access) clicking still jumps to the entry and puts the
// shareable URL in the address bar.
if (navigator.clipboard) {
  // Delegation also covers private entries added after sign-in.
  document.getElementById('collections').addEventListener('click', async (event) => {
    const btn = event.target.closest('.share');
    if (!btn) return;
    event.preventDefault();
    const slug = btn.dataset.slug;
    try {
      await navigator.clipboard.writeText(location.origin + location.pathname + '#' + slug);
    } catch {
      location.hash = slug;
      return;
    }
    const label = btn.querySelector('.share-live');
    btn.classList.add('copied');
    label.textContent = 'Copied';
    clearTimeout(btn.resetTimer);
    btn.resetTimer = setTimeout(() => {
      btn.classList.remove('copied');
      label.textContent = 'Copy link';
    }, 1600);
  });
}
