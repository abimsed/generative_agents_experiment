const uploadForm = document.getElementById('uploadForm');
const pdfFile = document.getElementById('pdfFile');
const statusEl = document.getElementById('status');
const uploadPanel = document.getElementById('uploadPanel');
const workspace = document.getElementById('workspace');
const pagesEl = document.getElementById('pages');
const topicList = document.getElementById('topicList');
const reactionPanel = document.getElementById('reactionPanel');
const modeSwitch = document.getElementById('modeSwitch');
const filenameEl = document.getElementById('filename');
const matchSummary = document.getElementById('matchSummary');

let currentDoc = null;
let currentMode = 'Abi';
let selectedTopic = null;

uploadForm.addEventListener('submit', async (e) => {
  e.preventDefault();

  const file = pdfFile.files[0];
  if (!file) return;

  statusEl.textContent =
    'Extracting text, locating concepts, and running the two agents…';

  const data = new FormData();
  data.append('file', file);

  try {
    const res = await fetch('/api/upload', {
      method: 'POST',
      body: data
    });

    const body = await res.json();

    if (!res.ok) {
      throw new Error(body.detail || 'Upload failed');
    }

    currentDoc = body;
    renderDocument();
  } catch (err) {
    statusEl.textContent = err.message;
  }
});

modeSwitch.addEventListener('click', (e) => {
  if (!e.target.matches('button')) return;

  currentMode = e.target.dataset.mode;

  modeSwitch
    .querySelectorAll('button')
    .forEach((b) => b.classList.toggle('active', b === e.target));

  refreshMarkers();

  if (selectedTopic) {
    showReaction(selectedTopic);
  }
});

function renderDocument() {
  uploadPanel.hidden = true;
  workspace.hidden = false;
  modeSwitch.hidden = false;

  filenameEl.textContent = currentDoc.filename;

  matchSummary.textContent =
    `${currentDoc.topics.length} concepts anchored · ${currentDoc.agent_mode} agents`;

  pagesEl.innerHTML = '';
  topicList.innerHTML = '';

  for (let i = 0; i < currentDoc.page_count; i++) {
    const wrap = document.createElement('div');
    wrap.className = 'page-wrap';
    wrap.dataset.page = i;

    const img = document.createElement('img');
    img.src = `/rendered/${currentDoc.document_id}/${i + 1}.png`;
    img.className = 'page-image';

    img.addEventListener('load', refreshMarkers);

    const overlay = document.createElement('div');
    overlay.className = 'page-overlay';

    wrap.append(img, overlay);
    pagesEl.appendChild(wrap);
  }

  currentDoc.topics.forEach((topic, idx) => {
    const item = document.createElement('button');
    item.className = 'topic-item';

    item.innerHTML = `
      <span class="topic-num">${idx + 1}</span>
      <span>
        <strong>${escapeHtml(topic.topic_label)}</strong>
        <small>
          Page ${topic.page + 1}
          · match ${Math.round(topic.confidence * 100)}%
        </small>
      </span>
    `;

    item.addEventListener('click', () => focusTopic(topic));

    topicList.appendChild(item);
  });

  setTimeout(refreshMarkers, 100);
}

function refreshMarkers() {
  if (!currentDoc) return;

  document
    .querySelectorAll('.page-overlay')
    .forEach((el) => (el.innerHTML = ''));

  for (let pageIndex = 0; pageIndex < currentDoc.page_count; pageIndex++) {
    const pageWrap = document.querySelector(
      `.page-wrap[data-page="${pageIndex}"]`
    );

    if (!pageWrap) continue;

    const img = pageWrap.querySelector('.page-image');
    const overlay = pageWrap.querySelector('.page-overlay');

    if (!img.complete || !img.naturalWidth) continue;

    const displayW = img.clientWidth;
    const displayH = img.clientHeight;

    const [pdfW, pdfH] = currentDoc.page_sizes[pageIndex];

    const sx = displayW / pdfW;
    const sy = displayH / pdfH;

    const pageTopics = currentDoc.topics
      .filter((topic) => topic.page === pageIndex)
      .map((topic) => {
        const [x0, y0, x1, y1] = topic.bbox;

        return {
          topic,
          box: {
            x0: x0 * sx,
            y0: y0 * sy,
            x1: x1 * sx,
            y1: y1 * sy
          }
        };
      });

    const clusters = clusterAnchors(pageTopics);

    clusters.forEach((cluster) => {
      const box = unionBoxes(cluster.map((item) => item.box));
      const topics = cluster.map((item) => item.topic);

      const highlight = document.createElement('button');

      highlight.className =
        `anchor-highlight${topics.length > 1 ? ' anchor-overlap' : ''}`;

      highlight.style.left = `${box.x0}px`;
      highlight.style.top = `${box.y0}px`;

      highlight.style.width =
        `${Math.max(24, box.x1 - box.x0)}px`;

      highlight.style.height =
        `${Math.max(18, box.y1 - box.y0)}px`;

      highlight.title =
        topics.length > 1
          ? `${topics.length} concepts share this passage`
          : topics[0].topic_label;

      highlight.addEventListener('click', () =>
        openAnchorCluster(topics)
      );

      const marker = document.createElement('button');

      marker.className =
        `reaction-marker mode-${currentMode.toLowerCase()}` +
        `${topics.length > 1 ? ' cluster-marker' : ''}`;

      marker.style.left =
        `${Math.max(6, displayW - 42)}px`;

      marker.style.top =
        `${Math.max(
          4,
          Math.min(displayH - 38, box.y0)
        )}px`;

      marker.innerHTML = markerContents(topics.length);

      marker.title =
        topics.length > 1
          ? `${topics.length} reactions in this area — ${currentMode}`
          : `${topics[0].topic_label} — ${currentMode}`;

      marker.addEventListener('click', () =>
        openAnchorCluster(topics)
      );

      overlay.append(highlight, marker);
    });
  }
}

function markerContents(count) {
  const base =
    currentMode === 'Compare'
      ? '👥'
      : currentMode === 'Abi'
      ? 'A'
      : 'T';

  return count > 1
    ? `
      <span>${base}</span>
      <span class="marker-count">${count}</span>
    `
    : `<span>${base}</span>`;
}

function openAnchorCluster(topics) {
  if (topics.length === 1) {
    showReaction(topics[0]);
    return;
  }

  selectedTopic = null;

  reactionPanel.innerHTML = `
    <div class="panel-kicker">
      Overlapping annotations
    </div>

    <h2>
      ${topics.length} concepts share this passage
    </h2>

    <p class="cluster-help">
      Choose a concept below. The PDF shows one merged highlight
      so annotations never cover each other.
    </p>

    <div class="cluster-options">
      ${topics
        .map(
          (topic) => `
            <button
              class="cluster-option"
              data-topic-id="${escapeHtml(topic.topic_id)}"
            >
              <strong>
                ${escapeHtml(topic.topic_label)}
              </strong>

              <small>
                Match ${Math.round(topic.confidence * 100)}%
              </small>
            </button>
          `
        )
        .join('')}
    </div>
  `;

  reactionPanel
    .querySelectorAll('.cluster-option')
    .forEach((btn) => {
      btn.addEventListener('click', () => {
        const topic = topics.find(
          (t) => t.topic_id === btn.dataset.topicId
        );

        if (topic) {
          showReaction(topic);
        }
      });
    });
}

function clusterAnchors(items) {
  const clusters = [];

  for (const item of items) {
    let matches = [];

    for (let i = 0; i < clusters.length; i++) {
      if (
        clusters[i].some((existing) =>
          boxesShouldMerge(existing.box, item.box)
        )
      ) {
        matches.push(i);
      }
    }

    if (!matches.length) {
      clusters.push([item]);
      continue;
    }

    const merged = [item];

    for (let i = matches.length - 1; i >= 0; i--) {
      merged.push(
        ...clusters.splice(matches[i], 1)[0]
      );
    }

    clusters.push(merged);
  }

  return clusters;
}

function boxesShouldMerge(a, b) {
  // Small tolerance helps merge nearly identical anchors.
  const tolerance = 5;

  const ix0 = Math.max(
    a.x0 - tolerance,
    b.x0 - tolerance
  );

  const iy0 = Math.max(
    a.y0 - tolerance,
    b.y0 - tolerance
  );

  const ix1 = Math.min(
    a.x1 + tolerance,
    b.x1 + tolerance
  );

  const iy1 = Math.min(
    a.y1 + tolerance,
    b.y1 + tolerance
  );

  if (ix1 <= ix0 || iy1 <= iy0) {
    return false;
  }

  const intersection =
    (ix1 - ix0) * (iy1 - iy0);

  const areaA = Math.max(
    1,
    (a.x1 - a.x0) * (a.y1 - a.y0)
  );

  const areaB = Math.max(
    1,
    (b.x1 - b.x0) * (b.y1 - b.y0)
  );

  const overlapOfSmaller =
    intersection / Math.min(areaA, areaB);

  return overlapOfSmaller >= 0.12;
}

function unionBoxes(boxes) {
  return boxes.reduce(
    (acc, box) => ({
      x0: Math.min(acc.x0, box.x0),
      y0: Math.min(acc.y0, box.y0),
      x1: Math.max(acc.x1, box.x1),
      y1: Math.max(acc.y1, box.y1)
    }),
    {
      x0: Infinity,
      y0: Infinity,
      x1: -Infinity,
      y1: -Infinity
    }
  );
}

function focusTopic(topic) {
  const page = document.querySelector(
    `.page-wrap[data-page="${topic.page}"]`
  );

  page?.scrollIntoView({
    behavior: 'smooth',
    block: 'center'
  });

  showReaction(topic);
}

function showReaction(topic) {
  selectedTopic = topic;

  if (currentMode === 'Compare') {
    reactionPanel.innerHTML = `
      <div class="panel-kicker">
        ${escapeHtml(topic.topic_label)}
      </div>

      <h2>Compare students</h2>

      <div class="compare-grid">
        ${studentCard(
          'Abi',
          topic.evaluations.Abi
        )}

        ${studentCard(
          'Tim',
          topic.evaluations.Tim
        )}
      </div>

      ${sourceCard(topic)}
    `;
  } else {
    const data =
      topic.evaluations[currentMode];

    reactionPanel.innerHTML = `
      <div class="student-header">
        <div class="avatar">
          ${currentMode[0]}
        </div>

        <div>
          <div class="panel-kicker">
            ${escapeHtml(topic.topic_label)}
          </div>

          <h2>${currentMode}</h2>
        </div>
      </div>

      ${reactionFields(data)}

      ${sourceCard(topic)}
    `;
  }
}

function studentCard(name, data) {
  return `
    <section class="student-card">
      <div class="student-mini">
        <span class="avatar small">
          ${name[0]}
        </span>

        <strong>
          ${name}
        </strong>

        <span class="confidence">
          ${escapeHtml(
            data.confidence_to_succeed || '—'
          )}
        </span>
      </div>

      ${reactionFields(data)}
    </section>
  `;
}

function reactionFields(data) {
  return `
    <div class="field">
      <label>
        💭 Internal monologue
      </label>

      <p>
        ${escapeHtml(
          data.internal_monologue || '—'
        )}
      </p>
    </div>

    <div class="field">
      <label>
        ⚠ Perceived concerns
      </label>

      <p>
        ${escapeHtml(
          data.perceived_concerns || '—'
        )}
      </p>
    </div>

    <div class="field">
      <label>
        📊 Confidence to succeed
      </label>

      <div class="confidence-pill">
        ${escapeHtml(
          data.confidence_to_succeed || '—'
        )}
      </div>
    </div>

    <div class="field">
      <label>
        → Immediate next step
      </label>

      <p>
        ${escapeHtml(
          data.immediate_next_step || '—'
        )}
      </p>
    </div>
  `;
}

function sourceCard(topic) {
  return `
    <details class="source-card">
      <summary>
        Why is this reaction placed here?
      </summary>

      <p>
        <strong>
          Matched text:
        </strong>

        ${escapeHtml(topic.anchor_text)}
      </p>

      <p>
        <strong>
          Anchor confidence:
        </strong>

        ${Math.round(
          topic.confidence * 100
        )}%
      </p>

      <p class="muted">
        Placement metadata is separate from
        the agent's structured output.
      </p>
    </details>
  `;
}

function escapeHtml(value) {
  return String(value ?? '').replace(
    /[&<>'"]/g,
    (c) =>
      ({
        '&': '&amp;',
        '<': '&lt;',
        '>': '&gt;',
        "'": '&#039;',
        '"': '&quot;'
      })[c]
  );
}