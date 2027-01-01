(() => {
  "use strict";

  const API_BASE_URL = "http://127.0.0.1:8000";

  const $ = (selector, root = document) =>
    root.querySelector(selector);

  // Mobile navigation
  const toggle = $(".menu-toggle");
  const nav = $(".desktop-nav");

  toggle?.addEventListener("click", () => {
    const open = nav?.classList.toggle("open") ?? false;
    toggle.setAttribute("aria-expanded", String(open));
  });

  nav?.querySelectorAll("a").forEach(a => {
    a.addEventListener("click", () => {
      nav.classList.remove("open");
      toggle?.setAttribute("aria-expanded", "false");
    });
  });

  const workspace = $("#workspace");
  const promptBox = $(".mock-prompt", workspace || document);
  const actionsBox = $(".mock-actions", workspace || document);
  const mockMain = $(".mock-main", workspace || document);
  const mockHeading = $(".mock-heading", workspace || document);

  // Replace the visual prompt with a functional project input.
  if (promptBox) {
    promptBox.innerHTML = `
      <textarea
        id="daemio-project-input"
        rows="3"
        placeholder="Describe your app, website, AI agent or project..."
      ></textarea>
      <button id="daemio-run-project" type="button">
        Start project ↗
      </button>
    `;
  }

  // Backend status
  if (mockHeading) {
    const status = document.createElement("span");
    status.id = "daemio-api-status";
    status.textContent = "Checking backend...";
    mockHeading.append(status);
  }

  // Execution results
  if (mockMain) {
    const output = document.createElement("section");
    output.id = "daemio-output";
    output.innerHTML = "<h4>DAEMIO activity</h4><p>Ready.</p>";
    mockMain.append(output);
  }

  function show(message, data) {
    const output = $("#daemio-output");
    if (!output) return;

    output.replaceChildren();

    const p = document.createElement("p");
    p.textContent = message;
    output.append(p);

    if (data !== undefined) {
      const pre = document.createElement("pre");
      pre.textContent =
        typeof data === "string"
          ? data
          : JSON.stringify(data, null, 2);
      output.append(pre);
    }
  }

  async function api(path, options = {}) {
    const response = await fetch(API_BASE_URL + path, {
      ...options,
      headers: {
        "Content-Type": "application/json",
        ...(options.headers || {})
      }
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(
        data.detail || `HTTP error ${response.status}`
      );
    }

    return data;
  }

  async function checkBackend() {
    const status = $("#daemio-api-status");

    try {
      const result = await api("/health");

      if (status) {
        status.textContent = "● BACKEND ONLINE";
      }

      show("DAEMIO backend connected.", result);
    } catch (error) {
      if (status) {
        status.textContent = "● BACKEND OFFLINE";
      }

      show(
        "Cannot connect to DAEMIO backend.",
        error.message
      );
    }
  }

  async function runProject() {
    const input = $("#daemio-project-input");
    const button = $("#daemio-run-project");

    const goal = input?.value.trim();

    if (!goal || goal.length < 5) {
      show("Please describe your project first.");
      return;
    }

    button.disabled = true;
    button.textContent = "DAEMIO is working...";

    show("Sending project to DAEMIO CORE...");

    try {
      const result = await api("/projects/execute", {
        method: "POST",
        body: JSON.stringify({
          goal,
          project_id: "daemio_web_" + Date.now(),
          conversation_id: "daemio_conversation_" + Date.now(),
          max_tasks: 8
        })
      });

      show("Project execution response received.", result);

    } catch (error) {
      show("Project execution failed.", error.message);

    } finally {
      button.disabled = false;
      button.textContent = "Start project ↗";
    }
  }

  $("#daemio-run-project")?.addEventListener(
    "click",
    runProject
  );

  // Workspace action cards
  const cards = actionsBox
    ? [...actionsBox.children]
    : [];

  const prompts = [
    "Design a specialist AI agent with capabilities, tools and safety boundaries.",
    "Explore an innovative idea and identify a practical solution.",
    "Create a complete application with frontend, backend and testing."
  ];

  cards.forEach((card, index) => {
    card.style.cursor = "pointer";

    card.addEventListener("click", () => {
      const input = $("#daemio-project-input");

      if (input) {
        input.value = prompts[index] || prompts[0];
        input.focus();
        show("Project description prepared. Select Start project.");
      }
    });
  });

  // Initial connection check
  checkBackend();

  // Helpers for future workspace controls
  window.DAEMIO = {
    checkBackend,
    getAgents: () => api("/agents"),
    getStatus: () => api("/status"),
    getWorkspaceFiles: () => api("/workspace/files")
  };

})();