/* AGW ACP Gateway Control Plane — Zero-Build, XSS-Safe DOM Client */
(function () {
    "use strict";

    const TOKEN_KEY = "agw_acp_panel_token_v1";
    const THEME_KEY = "agw_acp_theme_v1"; // light default

    const state = {
        token: sessionStorage.getItem(TOKEN_KEY) || "",
        authRequired: true,
        activeTab: "accounts",
        activeFlowId: null,
        activeFlowTerminal: false,
        flowPollTimer: null,
        logPollTimer: null,
        logSeq: 0,
        statsPollTimer: null,
        accounts: [],
        selectedIds: new Set(),
        expandedQuotaIds: new Set(),
        expandedErrorIds: new Set(),
        statsSeq: 0,
        consumptionSeq: 0,
        overviewSeq: 0,
        accountsSeq: 0,
        promptSettingsLoaded: false,
        promptSettingsDirty: false,
        promptSettingsBusy: false,
        sessionSettingsLoaded: false,
        sessionSettingsDirty: false,
        sessionSettingsBusy: false,
        sessionPolicyPresets: null,
        cachedModels: [],
        testMsgSeq: 0,
        testMsgAbort: null,
        defaultModel: "gemini-4-carbon-low",
    };

    const TAB_TITLES = {
        login: "Antigravity 认证",
        accounts: "Antigravity 凭证管理",
        stats: "调用统计",
        logs: "实时日志",
        overview: "配置与接入",
    };

    const QUOTA_WINDOW_LABELS = {
        "5h": "5 小时限额",
        weekly: "周限额",
        daily: "日限额",
        monthly: "月限额",
    };

    const $ = (id) => document.getElementById(id);

    // -----------------------------------------------------------------
    // Theme (Bright Light Porcelain Default + Crisp Slate Dark Toggle)
    // -----------------------------------------------------------------
    function applyTheme(theme) {
        const t = theme === "dark" ? "dark" : "light";
        document.documentElement.setAttribute("data-theme", t);
        try {
            localStorage.setItem(THEME_KEY, t);
        } catch (_) {}
        document.querySelectorAll("[data-theme-toggle]").forEach((btn) => {
            btn.textContent = t === "dark" ? "浅色" : "深色";
        });
    }

    function initTheme() {
        let saved = "light";
        try {
            saved = localStorage.getItem(THEME_KEY) || "light";
        } catch (_) {}
        applyTheme(saved);
        document.querySelectorAll("[data-theme-toggle]").forEach((btn) => {
            btn.addEventListener("click", () => {
                const cur = document.documentElement.getAttribute("data-theme");
                applyTheme(cur === "dark" ? "light" : "dark");
            });
        });
    }

    // -----------------------------------------------------------------
    // Toast & Helpers
    // -----------------------------------------------------------------
    function showToast(msg, type = "info") {
        const stack = $("toastStack");
        if (!stack) return;
        const el = document.createElement("div");
        el.className = "toast " + type;
        el.textContent = String(msg || "");
        stack.appendChild(el);
        setTimeout(() => el.remove(), 4200);
    }

    async function copyText(text, label, opts = {}) {
        const allowPromptFallback = Boolean(opts && opts.allowPromptFallback);
        try {
            if (navigator.clipboard && window.isSecureContext) {
                await navigator.clipboard.writeText(text);
            } else {
                const ta = document.createElement("textarea");
                ta.value = text;
                ta.setAttribute("readonly", "");
                ta.style.position = "fixed";
                ta.style.opacity = "0";
                document.body.appendChild(ta);
                ta.select();
                ta.setSelectionRange(0, text.length);
                const ok = document.execCommand("copy");
                ta.remove();
                if (!ok) {
                    throw new Error("execCommand copy rejected");
                }
            }
            showToast("已复制" + (label ? " " + label : ""), "success");
            return true;
        } catch (_) {
            if (allowPromptFallback && typeof window.prompt === "function") {
                window.prompt("当前 HTTP 环境限制自动复制，请直接复制下方内容：", String(text || ""));
                showToast("已在弹窗中展示" + (label ? " " + label : "") + "，请直接复制", "info");
                return false;
            }
            showToast("复制失败，请手动选中复制", "error");
            return false;
        }
    }

    function isSafeHttpsUrl(raw) {
        try {
            const parsed = new URL(String(raw || ""));
            return parsed.protocol === "https:";
        } catch (_) {
            return false;
        }
    }

    function formatTs(ts) {
        if (!ts || ts <= 0) return "-";
        return new Date(ts * 1000).toLocaleString("zh-CN", { hour12: false });
    }

    function formatTokens(n) {
        const val = Number(n || 0);
        if (!Number.isFinite(val) || val <= 0) return "0";
        if (val >= 1000000) return (val / 1000000).toFixed(2) + "M";
        if (val >= 10000) return (val / 1000).toFixed(1) + "K";
        return val.toLocaleString("en-US");
    }

    function formatUsd(n, digits) {
        const val = Number(n || 0);
        const zeroDigits = typeof digits === "number" ? Math.max(0, Math.min(6, digits)) : 2;
        if (!Number.isFinite(val) || val <= 0) return "$" + (0).toFixed(zeroDigits);
        const d = typeof digits === "number" ? zeroDigits : (val >= 100 ? 2 : (val >= 1 ? 3 : 4));
        return "$" + val.toFixed(d);
    }

    async function apiFetch(path, options = {}) {
        const headers = Object.assign({ "Content-Type": "application/json" }, options.headers || {});
        if (state.token) {
            headers["Authorization"] = "Bearer " + state.token;
        }
        const resp = await fetch(path, {
            method: options.method || "GET",
            headers,
            body: options.body !== undefined ? JSON.stringify(options.body) : undefined,
        });
        let data = {};
        try {
            data = await resp.json();
        } catch (_) {}
        if (resp.status === 401 && path !== "/auth/login") {
            state.token = "";
            sessionStorage.removeItem(TOKEN_KEY);
            showLoginView();
            throw new Error(data.detail || "登录已失效，请重新登录");
        }
        if (!resp.ok) {
            throw new Error(data.detail || data.error || ("HTTP " + resp.status));
        }
        return data;
    }

    // -----------------------------------------------------------------
    // Auth & View Switching
    // -----------------------------------------------------------------
    function stopAllTimers() {
        [
            ["flowPollTimer", "clearInterval"],
            ["logPollTimer", "clearInterval"],
            ["statsPollTimer", "clearInterval"],
        ].forEach(([key]) => {
            if (state[key]) {
                clearInterval(state[key]);
                state[key] = null;
            }
        });
    }

    function showUnconfiguredView() {
        stopAllTimers();
        closeEditModal();
        closeTestMsgModal();
        $("unconfiguredSection").classList.remove("hidden");
        $("loginSection").classList.add("hidden");
        $("mainSection").classList.add("hidden");
    }

    function showLoginView() {
        stopAllTimers();
        closeEditModal();
        closeTestMsgModal();
        state.promptSettingsDirty = false;
        state.promptSettingsLoaded = false;
        state.sessionSettingsDirty = false;
        state.sessionSettingsLoaded = false;
        state.activeFlowId = null;
        state.activeFlowTerminal = false;
        state.cachedModels = [];
        $("unconfiguredSection").classList.add("hidden");
        $("loginSection").classList.remove("hidden");
        $("mainSection").classList.add("hidden");
        const input = $("loginPassword");
        if (input) input.focus();
    }

    function showMainView() {
        $("unconfiguredSection").classList.add("hidden");
        $("loginSection").classList.add("hidden");
        $("mainSection").classList.remove("hidden");
        if (!state.authRequired) {
            $("loopbackBanner").classList.remove("hidden");
            $("logoutBtn").classList.add("hidden");
        } else {
            $("loopbackBanner").classList.add("hidden");
            $("logoutBtn").classList.remove("hidden");
        }
        renderSnippets();
        if (state.activeTab === "stats" && !state.statsPollTimer) {
            state.statsPollTimer = setInterval(() => {
                if (state.activeTab === "stats") loadStatsAll();
            }, 30000);
        }
        if ($("logAutoRefresh") && $("logAutoRefresh").checked && !state.logPollTimer) {
            state.logPollTimer = setInterval(() => {
                if (state.activeTab === "logs") loadLogs();
            }, 4000);
        }
        refreshAll();
    }

    async function checkSession() {
        try {
            const headers = state.token ? { Authorization: "Bearer " + state.token } : {};
            const resp = await fetch("/auth/session", { headers });
            let info = null;
            try {
                info = await resp.json();
            } catch (_) {
                info = null;
            }
            if (!resp.ok || !info || typeof info !== "object") {
                showLoginView();
                const detail = info && typeof info.detail === "string" ? info.detail : "HTTP " + resp.status;
                showToast("校验登录态失败: " + detail, "error");
                return;
            }
            if (info.version) {
                $("sidebarVersion").textContent = "v" + info.version;
            }
            if (info.panel_disabled_unconfigured) {
                showUnconfiguredView();
                return;
            }
            state.authRequired = Boolean(info.auth_required);
            if (info.authenticated) {
                showMainView();
            } else {
                showLoginView();
            }
        } catch (err) {
            showLoginView();
            showToast("无法连接网关状态接口: " + err.message, "error");
        }
    }

    function switchTab(tabName) {
        if (!TAB_TITLES[tabName]) return;
        state.activeTab = tabName;
        document.querySelectorAll(".nav-tab").forEach((btn) => {
            btn.classList.toggle("active", btn.dataset.tab === tabName);
        });
        document.querySelectorAll(".tab-panel").forEach((panel) => {
            panel.classList.toggle("active", panel.id === "tab-" + tabName);
        });
        $("topbarTitle").textContent = TAB_TITLES[tabName];

        if (state.statsPollTimer) {
            clearInterval(state.statsPollTimer);
            state.statsPollTimer = null;
        }

        if (tabName === "accounts") {
            loadAccounts();
        } else if (tabName === "stats") {
            loadStatsAll();
            state.statsPollTimer = setInterval(() => {
                if (state.activeTab === "stats") loadStatsAll();
            }, 30000);
        } else if (tabName === "overview") {
            loadOverview();
        } else if (tabName === "logs") {
            loadLogs();
        }
    }

    async function refreshAll() {
        const jobs = [loadAccounts(), loadOverview()];
        if (state.activeTab === "stats") jobs.push(loadStatsAll());
        if (state.activeTab === "logs") jobs.push(loadLogs());
        await Promise.allSettled(jobs);
    }

    // -----------------------------------------------------------------
    // Tab 1: Convenient OAuth Login & Callback
    // -----------------------------------------------------------------
    function statusBadgeInfo(st) {
        const map = {
            starting: { text: "启动中", cls: "info" },
            awaiting_callback: { text: "等待授权回调", cls: "warn" },
            exchanging: { text: "正在换取凭据", cls: "info" },
            completed: { text: "登录成功", cls: "success" },
            failed: { text: "登录失败", cls: "danger" },
            cancelled: { text: "已取消", cls: "neutral" },
            expired: { text: "已超时", cls: "danger" },
        };
        return map[st] || { text: st || "未知", cls: "neutral" };
    }

    function renderFlow(flow) {
        if (!flow) return;
        $("activeFlowCard").classList.remove("hidden");
        $("flowAccountId").textContent = flow.account_id || "-";
        $("flowIdText").textContent = flow.flow_id || "-";
        $("flowExpiresText").textContent = (flow.expires_in != null ? flow.expires_in : 0) + "s";

        const badge = $("flowStatusBadge");
        const bi = statusBadgeInfo(flow.status);
        badge.textContent = bi.text;
        badge.className = "pill " + bi.cls;

        const safeUrl = isSafeHttpsUrl(flow.auth_url) ? flow.auth_url : "";
        const link = $("flowAuthUrlLink");
        const openBtn = $("flowOpenUrlBtn");
        link.textContent = safeUrl || "(未返回有效 HTTPS 授权链接)";
        if (safeUrl) {
            link.href = safeUrl;
            openBtn.href = safeUrl;
            openBtn.classList.remove("hidden");
        } else {
            link.removeAttribute("href");
            openBtn.removeAttribute("href");
            openBtn.classList.add("hidden");
        }

        $("flowModeHint").textContent = flow.oauth_mode === "loopback" ? "Loopback + 手动粘贴均可" : "OOB 授权码 / 完整 URL";
        $("gatewayCallbackHint").textContent = window.location.origin + (flow.gateway_callback_url || "/auth/callback");

        const tail = Array.isArray(flow.output_tail) ? flow.output_tail : [];
        if (tail.length > 0) {
            $("flowOutputWrap").classList.remove("hidden");
            $("flowOutputTail").textContent = tail.join("\n");
        } else {
            $("flowOutputWrap").classList.add("hidden");
        }

        const terminal = ["completed", "failed", "cancelled", "expired"].includes(flow.status);
        state.activeFlowTerminal = terminal;
        $("submitCallbackBtn").disabled = terminal;
        $("pollCallbackBtn").disabled = terminal;
        $("cancelFlowBtn").disabled = terminal;

        if (terminal && state.flowPollTimer) {
            clearInterval(state.flowPollTimer);
            state.flowPollTimer = null;
        }
    }

    function startFlowPolling(flowId) {
        if (state.flowPollTimer) clearInterval(state.flowPollTimer);
        let inFlight = false;
        let consecutiveErrors = 0;
        state.flowPollTimer = setInterval(async () => {
            if (inFlight || !state.activeFlowId || state.activeFlowId !== flowId) return;
            inFlight = true;
            try {
                const flow = await apiFetch("/panel/accounts/login/status/" + encodeURIComponent(flowId));
                consecutiveErrors = 0;
                if (state.activeFlowId !== flowId) return;
                renderFlow(flow);
                if (flow.status === "completed") {
                    showToast("账号登录成功" + (flow.email ? "：" + flow.email : ""), "success");
                    loadAccounts();
                    loadOverview();
                } else if (flow.status === "failed" || flow.status === "expired") {
                    showToast("登录未完成: " + (flow.error || flow.status), "error");
                }
            } catch (_) {
                consecutiveErrors += 1;
                if (consecutiveErrors >= 4 && state.flowPollTimer) {
                    clearInterval(state.flowPollTimer);
                    state.flowPollTimer = null;
                }
            } finally {
                inFlight = false;
            }
        }, 2500);
    }

    async function handleStartLogin() {
        const btn = $("startLoginBtn");
        btn.disabled = true;
        btn.textContent = "正在启动 agy...";
        try {
            const rawProxy = $("loginProxyUrl").value.trim();
            const res = await apiFetch("/auth/start", {
                method: "POST",
                body: {
                    label: $("loginLabel").value.trim(),
                    account_id: $("loginAccountId").value.trim() || null,
                    proxy_url: rawProxy || null,
                    use_default_slot: $("loginUseDefaultSlot").checked,
                },
            });
            state.activeFlowId = res.flow_id;
            $("callbackUrlInput").value = "";
            renderFlow(res);
            if (res.status === "completed") {
                showToast("该槽位已完成授权" + (res.email ? "：" + res.email : ""), "success");
                loadAccounts();
            } else {
                showToast("已生成官方 Google 登录链接，请完成授权并提交回调", "info");
                startFlowPolling(res.flow_id);
            }
        } catch (err) {
            showToast("发起登录失败: " + err.message, "error");
        } finally {
            btn.disabled = false;
            btn.textContent = "获取登录链接";
        }
    }

    async function handleSubmitCallback() {
        const raw = $("callbackUrlInput").value.trim();
        if (!raw) {
            showToast("请先粘贴完整回调 URL 或授权码", "error");
            return;
        }
        const myFlowId = state.activeFlowId;
        const btn = $("submitCallbackBtn");
        btn.disabled = true;
        btn.textContent = "正在换取凭据...";
        try {
            const res = await apiFetch("/auth/callback-url", {
                method: "POST",
                body: { flow_id: myFlowId, callback_url: raw },
            });
            if (myFlowId && state.activeFlowId !== myFlowId) return;
            renderFlow(res);
            $("callbackUrlInput").value = "";
            showToast("账号登录成功" + (res.email ? "：" + res.email : ""), "success");
            await Promise.allSettled([loadAccounts(), loadOverview()]);
        } catch (err) {
            showToast("回调提交失败: " + err.message, "error");
        } finally {
            if (!myFlowId || state.activeFlowId === myFlowId) {
                btn.disabled = Boolean(state.activeFlowTerminal);
            }
            btn.textContent = "提交回调完成登录";
        }
    }

    async function handlePollCallback() {
        const myFlowId = state.activeFlowId;
        if (!myFlowId) return;
        const btn = $("pollCallbackBtn");
        btn.disabled = true;
        btn.textContent = "检测中...";
        try {
            const res = await apiFetch("/auth/callback", {
                method: "POST",
                body: { flow_id: myFlowId, timeout: 4 },
            });
            if (state.activeFlowId !== myFlowId) return;
            renderFlow(res);
            if (res.status === "completed") {
                showToast("检测到授权已完成" + (res.email ? "：" + res.email : ""), "success");
                await Promise.allSettled([loadAccounts(), loadOverview()]);
            } else {
                showToast("仍在等待授权回调，远程服务器请直接粘贴回调 URL", "info");
            }
        } catch (err) {
            showToast("检测失败: " + err.message, "error");
        } finally {
            if (state.activeFlowId === myFlowId) {
                btn.disabled = Boolean(state.activeFlowTerminal);
            }
            btn.textContent = "检测自动回调";
        }
    }

    async function handleCancelFlow() {
        if (!state.activeFlowId) return;
        try {
            const res = await apiFetch("/panel/accounts/login/cancel/" + encodeURIComponent(state.activeFlowId), {
                method: "POST",
            });
            renderFlow(res);
            showToast("已取消当前登录流程", "info");
        } catch (err) {
            showToast("取消失败: " + err.message, "error");
        }
    }

    // -----------------------------------------------------------------
    // Quota Bar Helpers (AGW Style)
    // -----------------------------------------------------------------
    function quotaLevelClass(remainingPct) {
        const pct = Number(remainingPct || 0);
        if (pct < 10) return "q-crit";
        if (pct < 30) return "q-low";
        if (pct < 50) return "q-mid";
        return "q-high";
    }

    function formatQuotaReset(isoStr, bjFallback) {
        if (!isoStr) return "";
        const ms = Date.parse(isoStr);
        const bjText = bjFallback || "";
        if (Number.isNaN(ms)) return bjText ? "重置 " + bjText : "";
        const diffSec = Math.floor((ms - Date.now()) / 1000);
        let rel = "";
        if (diffSec <= 0) {
            rel = "即将重置";
        } else if (diffSec < 3600) {
            rel = "约 " + Math.max(1, Math.floor(diffSec / 60)) + " 分钟后";
        } else if (diffSec < 86400) {
            const h = Math.floor(diffSec / 3600);
            const m = Math.floor((diffSec % 3600) / 60);
            rel = "约 " + h + " 小时" + (m > 0 ? " " + m + " 分" : "") + "后";
        } else {
            const d = Math.floor(diffSec / 86400);
            const h = Math.floor((diffSec % 86400) / 3600);
            rel = "约 " + d + " 天" + (h > 0 ? " " + h + " 小时" : "") + "后";
        }
        return "重置 " + (bjText || isoStr.slice(5, 16)) + "（" + rel + "）";
    }

    function buildQuotaBarRow(label, remainingPct, resetIso, resetBj, tooltip) {
        const rawPct = Number(remainingPct);
        const pct = Number.isFinite(rawPct) ? Math.max(0, Math.min(100, rawPct)) : 0;
        const cls = quotaLevelClass(pct);
        const row = document.createElement("div");
        row.className = "quota-bucket-row";
        if (tooltip) row.title = tooltip;

        const head = document.createElement("div");
        head.className = "quota-bucket-head";
        const nameEl = document.createElement("span");
        nameEl.className = "quota-bucket-name";
        nameEl.textContent = label;
        const pctEl = document.createElement("span");
        pctEl.className = "quota-bucket-pct " + cls;
        pctEl.textContent = "剩余 " + (Number.isInteger(pct) ? pct : pct.toFixed(1)) + "%";
        head.appendChild(nameEl);
        head.appendChild(pctEl);
        row.appendChild(head);

        const track = document.createElement("div");
        track.className = "quota-track";
        const fill = document.createElement("div");
        fill.className = "quota-fill " + cls;
        fill.style.width = pct.toFixed(1) + "%";
        track.appendChild(fill);
        row.appendChild(track);

        const resetStr = formatQuotaReset(resetIso, resetBj);
        if (resetStr) {
            const rEl = document.createElement("div");
            rEl.className = "quota-reset";
            rEl.textContent = resetStr;
            row.appendChild(rEl);
        }
        return row;
    }

    const QUOTA_GROUP_LABELS = {
        "gemini models": "Gemini 模型",
        "claude and gpt models": "Claude 和 GPT 模型",
    };

    function translateQuotaGroupName(name) {
        const key = String(name || "").trim().toLowerCase();
        return QUOTA_GROUP_LABELS[key] || name || "模型分组";
    }

    function translateQuotaGroupDesc(desc) {
        if (!desc) return "";
        const m = String(desc).match(/^models within this group:\s*(.+)$/i);
        return m ? "此分组包含：" + m[1].trim() : String(desc);
    }

    function buildQuotaSection(quota) {
        if (!quota || typeof quota !== "object") return null;
        const wrap = document.createElement("div");
        wrap.className = "quota-panel";

        const head = document.createElement("div");
        head.className = "quota-panel-head";

        const titleWrap = document.createElement("div");
        titleWrap.className = "quota-panel-title";
        const tText = document.createElement("span");
        tText.textContent = "Antigravity 额度详情";
        titleWrap.appendChild(tText);

        if (quota.source) {
            const hasSummary = quota.source.includes("retrieveUserQuotaSummary");
            const srcPill = document.createElement("span");
            srcPill.className = "pill info";
            srcPill.textContent = hasSummary ? "5h / 周双窗口" : "模型池";
            srcPill.title = quota.source;
            titleWrap.appendChild(srcPill);
        }

        const tsEl = document.createElement("span");
        tsEl.className = "quota-panel-ts";
        tsEl.textContent = quota.fetched_at ? "查于 " + formatTs(quota.fetched_at) : "";
        head.appendChild(titleWrap);
        head.appendChild(tsEl);
        wrap.appendChild(head);

        if (!quota.success && quota.error) {
            const errEl = document.createElement("div");
            errEl.className = "quota-error-line";
            errEl.textContent = "额度查询失败: " + quota.error;
            wrap.appendChild(errEl);
            return wrap;
        }

        const groups = Array.isArray(quota.groups) ? quota.groups : [];
        const modelGroups = Array.isArray(quota.model_groups) ? quota.model_groups : [];
        if (groups.length === 0 && modelGroups.length === 0) {
            const emptyEl = document.createElement("div");
            emptyEl.className = "quota-reset";
            emptyEl.textContent = "上游未返回具体配额桶数据。";
            wrap.appendChild(emptyEl);
            return wrap;
        }

        const grid = document.createElement("div");
        grid.className = "quota-groups-grid";

        const coveredFamilies = new Set();
        groups.forEach((g) => {
            const card = document.createElement("div");
            card.className = "quota-group-card";
            const gh = document.createElement("div");
            gh.className = "quota-group-head";
            const gn = document.createElement("span");
            gn.className = "quota-group-name";
            gn.textContent = translateQuotaGroupName(g.displayName);
            const gp = document.createElement("span");
            gp.className = "pill neutral";
            gp.textContent = "双窗口";
            gh.appendChild(gn);
            gh.appendChild(gp);
            card.appendChild(gh);
            if (g.description) {
                const desc = document.createElement("div");
                desc.className = "quota-group-desc";
                desc.textContent = translateQuotaGroupDesc(g.description);
                card.appendChild(desc);
            }
            const buckets = Array.isArray(g.buckets) ? g.buckets : [];
            buckets.forEach((b) => {
                const wLabel = QUOTA_WINDOW_LABELS[b.window] || b.displayName || b.bucketId || "配额";
                const pct = b.remainingPercent != null ? b.remainingPercent : Number(b.remainingFraction || 0) * 100;
                card.appendChild(buildQuotaBarRow(wLabel, pct, b.resetTime, b.resetTimeBeijing, b.description || ""));
            });
            if (buckets.length > 0) {
                const lowName = String(g.displayName || "").toLowerCase();
                if (lowName.includes("gemini")) {
                    const hasPro = lowName.includes("pro");
                    const hasFlash = lowName.includes("flash");
                    if (hasPro) coveredFamilies.add("gemini-pro");
                    if (hasFlash) coveredFamilies.add("gemini-flash");
                    if (!hasPro && !hasFlash) {
                        coveredFamilies.add("gemini");
                        coveredFamilies.add("gemini-pro");
                        coveredFamilies.add("gemini-flash");
                    }
                }
                if (lowName.includes("claude")) coveredFamilies.add("claude");
                if (lowName.includes("gpt") || lowName.includes("openai")) coveredFamilies.add("gpt");
            }
            grid.appendChild(card);
        });

        // Only show fallback `模型族实时剩余` card for families NOT already covered by dual-window summary groups.
        const extraModelGroups = modelGroups.filter((mg) => {
            const gk = String(mg.groupKey || "").toLowerCase();
            return !coveredFamilies.has(gk);
        });

        if (extraModelGroups.length > 0) {
            const mCard = document.createElement("div");
            mCard.className = "quota-group-card";
            const mh = document.createElement("div");
            mh.className = "quota-group-head";
            const mn = document.createElement("span");
            mn.className = "quota-group-name";
            mn.textContent = "模型族实时剩余";
            const mp = document.createElement("span");
            mp.className = "pill neutral";
            mp.textContent = "模型池";
            mh.appendChild(mn);
            mh.appendChild(mp);
            mCard.appendChild(mh);
            extraModelGroups.forEach((mg) => {
                const pct = mg.remainingPercent != null ? mg.remainingPercent : Number(mg.remainingFraction || 0) * 100;
                const tip = Array.isArray(mg.models) && mg.models.length > 0 ? "包含模型: " + mg.models.join(", ") : "";
                mCard.appendChild(buildQuotaBarRow(mg.displayName || mg.groupKey || "Model", pct, mg.resetTime, mg.resetTimeBeijing, tip));
            });
            grid.appendChild(mCard);
        }

        wrap.appendChild(grid);
        return wrap;
    }

    function summarizeQuotaToast(res) {
        const parts = [];
        const groups = Array.isArray(res.groups) ? res.groups : [];
        groups.forEach((g) => {
            const bStr = (g.buckets || [])
                .map((b) => {
                    const wl = QUOTA_WINDOW_LABELS[b.window] || b.window || "";
                    const pct = b.remainingPercent != null ? b.remainingPercent : Math.round(Number(b.remainingFraction || 0) * 100);
                    return wl + " " + pct + "%";
                })
                .join(" / ");
            if (bStr) parts.push(translateQuotaGroupName(g.displayName) + ": " + bStr);
        });
        if (parts.length === 0) {
            const mgs = Array.isArray(res.model_groups) ? res.model_groups : [];
            mgs.forEach((mg) => {
                parts.push((mg.displayName || mg.groupKey || "Model") + " " + mg.remainingPercent + "%");
            });
        }
        return parts.length > 0 ? parts.join(" · ") : "查询成功";
    }

    function compactQuotaBadgeText(quota) {
        if (!quota || !quota.success) return "";
        const bits = [];
        const groups = Array.isArray(quota.groups) ? quota.groups : [];
        groups.forEach((g) => {
            const buckets = Array.isArray(g.buckets) ? g.buckets : [];
            if (buckets.length === 0) return;
            const low = String(g.displayName || "").toLowerCase();
            const prefix = low.includes("gemini") ? "Gemini" : (low.includes("claude") ? "Claude/GPT" : (g.displayName || ""));
            const bBits = buckets.slice(0, 2).map((b) => {
                const tag = b.window === "5h" ? "5h" : (b.window === "weekly" ? "周" : (b.window || ""));
                const pct = b.remainingPercent != null ? b.remainingPercent : Math.round(Number(b.remainingFraction || 0) * 100);
                return tag ? tag + " " + pct + "%" : pct + "%";
            });
            if (bBits.length > 0) bits.push((prefix ? prefix + " " : "") + bBits.join("/"));
        });
        if (bits.length === 0) {
            const mgs = Array.isArray(quota.model_groups) ? quota.model_groups : [];
            mgs.slice(0, 2).forEach((m) => {
                if (m && m.remainingPercent != null) {
                    bits.push((m.displayName || m.groupKey || "Model") + " " + m.remainingPercent + "%");
                }
            });
        }
        return bits.join(" · ");
    }

    function tierBadgeInfo(tierName, tierId) {
        const raw = ((tierName || "") + " " + (tierId || "")).toLowerCase();
        if (!tierName && !tierId) return null;
        if (raw.includes("ultra")) return { text: "Tier: ULTRA", cls: "badge-tier-ultra" };
        if (raw.includes("pro")) return { text: "Tier: PRO", cls: "badge-tier-pro" };
        if (raw.includes("free")) return { text: "Tier: FREE", cls: "badge-tier-free" };
        return { text: "Tier: " + (tierName || tierId), cls: "badge-tier-free" };
    }

    // -----------------------------------------------------------------
    // Tab 2: Antigravity Credentials Pool (AGW Horizontal Cards)
    // -----------------------------------------------------------------
    function updateSelectionSummary(visibleIds) {
        const visibleSet = new Set(visibleIds);
        const selectedVisible = visibleIds.filter((id) => state.selectedIds.has(id));
        Array.from(state.selectedIds).forEach((id) => {
            if (!visibleSet.has(id)) state.selectedIds.delete(id);
        });
        $("selectedAccountsCount").textContent = "已选 " + selectedVisible.length + " 项";
        const selAll = $("selectAllAccounts");
        selAll.checked = visibleIds.length > 0 && selectedVisible.length === visibleIds.length;
        selAll.indeterminate = selectedVisible.length > 0 && selectedVisible.length < visibleIds.length;
    }

    function getFilteredAccounts() {
        const mode = $("accountStatusFilter").value || "all";
        return state.accounts.filter((a) => {
            if (mode === "enabled") return Boolean(a.enabled);
            if (mode === "disabled") return !a.enabled;
            if (mode === "error") return Boolean(a.last_error) || a.raw_status === "error";
            return true;
        });
    }

    function buildCredCard(acct, visibleIds) {
        const card = document.createElement("div");
        card.className = "cred-card" + (acct.enabled ? "" : " disabled");

        const header = document.createElement("div");
        header.className = "cred-header";

        // Left identity block
        const identity = document.createElement("div");
        identity.className = "cred-identity";

        const chk = document.createElement("input");
        chk.type = "checkbox";
        chk.checked = state.selectedIds.has(acct.account_id);
        chk.setAttribute("aria-label", "选择账号 " + acct.account_id);
        chk.addEventListener("change", () => {
            if (chk.checked) state.selectedIds.add(acct.account_id);
            else state.selectedIds.delete(acct.account_id);
            updateSelectionSummary(visibleIds);
        });
        identity.appendChild(chk);

        const idText = document.createElement("div");
        idText.className = "cred-identity-text";

        const fname = document.createElement("div");
        fname.className = "cred-filename";
        fname.textContent = "slot-" + acct.account_id;
        if (acct.label && acct.label !== acct.account_id) {
            const rem = document.createElement("span");
            rem.className = "cred-remark";
            rem.textContent = "(" + acct.label + ")";
            fname.appendChild(rem);
        }
        idText.appendChild(fname);

        const emailEl = document.createElement("div");
        emailEl.className = "cred-email" + (acct.email ? "" : " is-empty");
        emailEl.textContent = acct.email || "未识别邮箱（登录或查额度后自动记录）";
        idText.appendChild(emailEl);

        const u = acct.usage || {};
        const submeta = document.createElement("div");
        submeta.className = "cred-submeta";
        [
            "调用 " + (acct.total_requests || 0) + (acct.total_errors ? " (错 " + acct.total_errors + ")" : ""),
            "Prompt " + formatTokens(u.prompt_tokens) + " (缓存 " + formatTokens(u.cached_read_tokens) + ")",
            "Output " + formatTokens(u.output_tokens) + (u.thought_tokens ? " (思考 " + formatTokens(u.thought_tokens) + ")" : ""),
            "代理 " + (acct.proxy_url_masked || "直连/全局"),
        ].forEach((t) => {
            const sp = document.createElement("span");
            sp.textContent = t;
            submeta.appendChild(sp);
        });
        idText.appendChild(submeta);
        identity.appendChild(idText);

        // Right AGW status badge cluster
        const statusRow = document.createElement("div");
        statusRow.className = "cred-status";

        const stBadge = document.createElement("span");
        if (!acct.enabled) {
            stBadge.className = "status-badge disabled";
            stBadge.textContent = "已禁用";
        } else if (acct.raw_status === "ready") {
            stBadge.className = "status-badge enabled";
            stBadge.textContent = "已启用";
        } else if (acct.raw_status === "error") {
            stBadge.className = "status-badge danger";
            stBadge.textContent = "异常";
        } else {
            stBadge.className = "status-badge badge-warn";
            stBadge.textContent = acct.raw_status === "pending_login" ? "待登录" : "未授权";
        }
        statusRow.appendChild(stBadge);

        const errBadge = document.createElement("span");
        if (acct.last_error) {
            errBadge.className = "error-codes";
            errBadge.textContent = "有报错";
            errBadge.title = acct.last_error;
        } else {
            errBadge.className = "status-badge badge-ok";
            errBadge.textContent = "无错误";
        }
        statusRow.appendChild(errBadge);

        const tierInfo = tierBadgeInfo(acct.tier_name, acct.tier_id);
        if (tierInfo) {
            const tBadge = document.createElement("span");
            tBadge.className = "status-badge " + tierInfo.cls;
            tBadge.textContent = tierInfo.text;
            tBadge.title = (acct.tier_name || "") + (acct.tier_id ? " (" + acct.tier_id + ")" : "");
            statusRow.appendChild(tBadge);
        }

        const qMini = compactQuotaBadgeText(acct.quota);
        if (qMini) {
            const qBadge = document.createElement("span");
            qBadge.className = "cooldown-badge";
            qBadge.textContent = qMini;
            statusRow.appendChild(qBadge);
        }

        const alive = Boolean(acct.daemons && (acct.daemons.chat_daemon_alive || acct.daemons.tool_daemon_alive));
        const dBadge = document.createElement("span");
        dBadge.className = "status-badge " + (alive ? "badge-credit-on" : "badge-credit-off");
        dBadge.textContent = alive ? "ACP: ON" : "ACP: IDLE";
        statusRow.appendChild(dBadge);

        header.appendChild(identity);
        header.appendChild(statusRow);
        card.appendChild(header);

        // AGW Action Bar
        const actions = document.createElement("div");
        actions.className = "cred-actions";

        const toggleBtn = document.createElement("button");
        toggleBtn.type = "button";
        toggleBtn.className = "cred-btn " + (acct.enabled ? "disable" : "enable");
        toggleBtn.textContent = acct.enabled ? "禁用" : "启用";
        toggleBtn.addEventListener("click", async () => {
            toggleBtn.disabled = true;
            try {
                await apiFetch("/panel/accounts/" + encodeURIComponent(acct.account_id) + "/toggle", {
                    method: "POST",
                    body: { enabled: !acct.enabled },
                });
                showToast((acct.enabled ? "已禁用 " : "已启用 ") + acct.account_id, "success");
                loadAccounts();
            } catch (err) {
                showToast("操作失败: " + err.message, "error");
            } finally {
                toggleBtn.disabled = false;
            }
        });
        actions.appendChild(toggleBtn);

        const quotaBtn = document.createElement("button");
        quotaBtn.type = "button";
        quotaBtn.className = "cred-btn";
        quotaBtn.textContent = "查看额度";
        quotaBtn.addEventListener("click", async () => {
            quotaBtn.disabled = true;
            quotaBtn.textContent = "查询中...";
            try {
                const res = await apiFetch("/panel/accounts/" + encodeURIComponent(acct.account_id) + "/quota", {
                    method: "POST",
                });
                state.expandedQuotaIds.add(acct.account_id);
                showToast("slot-" + acct.account_id + " · " + summarizeQuotaToast(res), "success");
                loadAccounts();
            } catch (err) {
                state.expandedQuotaIds.add(acct.account_id);
                showToast("slot-" + acct.account_id + " 查额度失败: " + err.message, "error");
                loadAccounts();
            } finally {
                quotaBtn.disabled = false;
                quotaBtn.textContent = "查看额度";
            }
        });
        actions.appendChild(quotaBtn);

        const probeBtn = document.createElement("button");
        probeBtn.type = "button";
        probeBtn.className = "cred-btn";
        probeBtn.textContent = "检验";
        probeBtn.addEventListener("click", async () => {
            probeBtn.disabled = true;
            probeBtn.textContent = "检验中...";
            try {
                const res = await apiFetch("/panel/accounts/" + encodeURIComponent(acct.account_id) + "/probe", {
                    method: "POST",
                });
                const tierNote = res.tier_name ? " · " + res.tier_name : "";
                showToast("slot-" + acct.account_id + " 检验通过" + tierNote + "：" + res.model_count + " 个模型 (" + res.latency_ms + "ms)", "success");
                loadAccounts();
            } catch (err) {
                showToast("slot-" + acct.account_id + " 检验失败: " + err.message, "error");
                loadAccounts();
            } finally {
                probeBtn.disabled = false;
                probeBtn.textContent = "检验";
            }
        });
        actions.appendChild(probeBtn);

        const testMsgBtn = document.createElement("button");
        testMsgBtn.type = "button";
        testMsgBtn.className = "cred-btn";
        testMsgBtn.textContent = "消息测试";
        testMsgBtn.addEventListener("click", () => openTestMsgModal(acct));
        actions.appendChild(testMsgBtn);

        const editBtn = document.createElement("button");
        editBtn.type = "button";
        editBtn.className = "cred-btn";
        editBtn.textContent = "代理/备注";
        editBtn.addEventListener("click", () => openEditModal(acct));
        actions.appendChild(editBtn);

        const reloginBtn = document.createElement("button");
        reloginBtn.type = "button";
        reloginBtn.className = "cred-btn";
        reloginBtn.textContent = "重新登录";
        reloginBtn.addEventListener("click", () => {
            $("loginAccountId").value = acct.account_id;
            $("loginLabel").value = acct.label || "";
            $("loginProxyUrl").value = "";
            $("loginUseDefaultSlot").checked = Boolean(acct.is_default_slot);
            switchTab("login");
            showToast("已填入槽位 " + acct.account_id + "，点击「获取登录链接」即可重新授权", "info");
        });
        actions.appendChild(reloginBtn);

        const restartBtn = document.createElement("button");
        restartBtn.type = "button";
        restartBtn.className = "cred-btn";
        restartBtn.textContent = "重启进程";
        restartBtn.addEventListener("click", async () => {
            restartBtn.disabled = true;
            try {
                await apiFetch("/panel/accounts/" + encodeURIComponent(acct.account_id) + "/restart", { method: "POST" });
                showToast("已回收 slot-" + acct.account_id + " 的 ACP 子进程", "success");
                loadAccounts();
            } catch (err) {
                showToast("重启失败: " + err.message, "error");
            } finally {
                restartBtn.disabled = false;
            }
        });
        actions.appendChild(restartBtn);

        const errBtn = document.createElement("button");
        errBtn.type = "button";
        errBtn.className = "cred-btn";
        errBtn.textContent = "查看报错";
        errBtn.addEventListener("click", () => {
            if (!acct.last_error) {
                showToast("slot-" + acct.account_id + " 当前无报错记录", "info");
                return;
            }
            if (state.expandedErrorIds.has(acct.account_id)) state.expandedErrorIds.delete(acct.account_id);
            else state.expandedErrorIds.add(acct.account_id);
            renderAccountsList();
        });
        actions.appendChild(errBtn);

        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "cred-btn delete";
        delBtn.textContent = acct.is_default_slot ? "移除" : "删除";
        delBtn.addEventListener("click", async () => {
            const msg = acct.is_default_slot
                ? "确定要从面板移除默认槽位 default 的登记记录吗？"
                : "确定要删除凭证槽位 " + acct.account_id + " 及其隔离目录吗？";
            if (!window.confirm(msg)) return;
            delBtn.disabled = true;
            try {
                await apiFetch("/panel/accounts/" + encodeURIComponent(acct.account_id), { method: "DELETE" });
                state.selectedIds.delete(acct.account_id);
                showToast("已删除 slot-" + acct.account_id, "success");
                loadAccounts();
            } catch (err) {
                showToast("删除失败: " + err.message, "error");
            } finally {
                delBtn.disabled = false;
            }
        });
        actions.appendChild(delBtn);

        card.appendChild(actions);

        // Expandable Error Drawer
        if (acct.last_error && state.expandedErrorIds.has(acct.account_id)) {
            const det = document.createElement("div");
            det.className = "cred-details";
            const box = document.createElement("div");
            box.className = "cred-content is-errors";
            box.textContent = "最近报错: " + acct.last_error;
            det.appendChild(box);
            card.appendChild(det);
        }

        // Inline AGW Quota Progress Panel (auto-shown when quota snapshot exists)
        if (acct.quota) {
            const qBox = buildQuotaSection(acct.quota);
            if (qBox) card.appendChild(qBox);
        }

        return card;
    }

    function renderAccountsList() {
        const filtered = getFilteredAccounts();
        const visibleIds = filtered.map((a) => a.account_id);
        updateSelectionSummary(visibleIds);

        const listEl = $("accountsList");
        listEl.replaceChildren();
        if (state.accounts.length === 0) {
            const empty = document.createElement("div");
            empty.className = "empty-dashed";
            empty.textContent = "暂无已登记的面板凭证槽位，点击右上角「+ 登录新账号」开始。";
            listEl.appendChild(empty);
            return;
        }
        if (filtered.length === 0) {
            const empty = document.createElement("div");
            empty.className = "empty-dashed";
            empty.textContent = "当前状态筛选下没有匹配的凭证。";
            listEl.appendChild(empty);
            return;
        }
        filtered.forEach((acct) => listEl.appendChild(buildCredCard(acct, visibleIds)));
    }

    async function loadAccounts() {
        const mySeq = ++state.accountsSeq;
        try {
            const data = await apiFetch("/panel/accounts");
            if (mySeq !== state.accountsSeq) return;
            const items = Array.isArray(data.accounts) ? data.accounts : [];
            state.accounts = items;
            const validIds = new Set(items.map((a) => a.account_id));
            Array.from(state.selectedIds).forEach((id) => {
                if (!validIds.has(id)) state.selectedIds.delete(id);
            });

            const summary = data.summary || {};
            const disabledOrErr = items.filter((a) => !a.enabled || a.raw_status === "error" || Boolean(a.last_error)).length;
            const lowOrPending = items.filter((a) => {
                if (!a.enabled || a.raw_status === "error") return false;
                if (a.raw_status !== "ready") return true;
                const q = a.quota;
                if (!q || !q.success) return false;
                const allB = (q.groups || []).flatMap((g) => g.buckets || []);
                const allMg = Array.isArray(q.model_groups) ? q.model_groups : [];
                return (
                    allB.some((b) => Number(b.remainingFraction) < 0.1) ||
                    allMg.some((m) => Number(m.remainingFraction) < 0.1)
                );
            }).length;

            $("navAccountCount").textContent = String(summary.total || 0);
            $("kpiTotalAccounts").textContent = String(summary.total || 0);
            $("kpiReadyAccounts").textContent = String(summary.ready || 0);
            $("kpiPendingAccounts").textContent = String(lowOrPending);
            $("kpiDisabledAccounts").textContent = String(disabledOrErr);

            const notice = $("accountsModeNotice");
            if (items.length === 0) {
                notice.classList.remove("hidden");
                notice.textContent =
                    "当前处于单号默认模式：若已通过命令行登录默认槽位，网关会直接使用默认数据目录；也可在「Antigravity 认证」中新增多号隔离池。";
            } else {
                notice.classList.add("hidden");
            }

            renderAccountsList();
        } catch (err) {
            if (mySeq !== state.accountsSeq) return;
            showToast("加载凭证列表失败: " + err.message, "error");
        }
    }

    function getVisibleSelectedIds() {
        const visibleSet = new Set(getFilteredAccounts().map((a) => a.account_id));
        return Array.from(state.selectedIds).filter((id) => visibleSet.has(id));
    }

    async function runBatchToggle(enabled) {
        const ids = getVisibleSelectedIds();
        if (ids.length === 0) {
            showToast("请先勾选要操作的凭证", "info");
            return;
        }
        const btn = enabled ? $("batchEnableBtn") : $("batchDisableBtn");
        btn.disabled = true;
        try {
            const res = await apiFetch("/panel/accounts/batch/toggle", {
                method: "POST",
                body: { account_ids: ids, enabled },
            });
            const okCount = Number(res.succeeded || 0);
            const failCount = Number(res.failed || 0);
            const sev = okCount === 0 ? "error" : (failCount > 0 ? "info" : "success");
            showToast((enabled ? "批量启用" : "批量禁用") + "完成：成功 " + okCount + " / " + (res.total || 0), sev);
            loadAccounts();
        } catch (err) {
            showToast("批量操作失败: " + err.message, "error");
        } finally {
            btn.disabled = false;
        }
    }

    async function runBatchDelete() {
        const ids = getVisibleSelectedIds();
        if (ids.length === 0) {
            showToast("请先勾选要删除的凭证", "info");
            return;
        }
        if (!window.confirm("确定要删除当前可见且已勾选的 " + ids.length + " 个凭证槽位及其隔离目录吗？")) return;
        const btn = $("batchDeleteBtn");
        btn.disabled = true;
        try {
            const res = await apiFetch("/panel/accounts/batch/delete", {
                method: "POST",
                body: { account_ids: ids },
            });
            (Array.isArray(res.items) ? res.items : []).forEach((it) => {
                if (it && it.success && it.account_id) state.selectedIds.delete(it.account_id);
            });
            const okCount = Number(res.succeeded || 0);
            const failCount = Number(res.failed || 0);
            const sev = okCount === 0 ? "error" : (failCount > 0 ? "info" : "success");
            showToast("批量删除完成：成功 " + okCount + " / " + (res.total || 0), sev);
            loadAccounts();
        } catch (err) {
            showToast("批量删除失败: " + err.message, "error");
        } finally {
            btn.disabled = false;
        }
    }

    async function runBatchQuotaRefresh() {
        const btn = $("refreshAllQuotasBtn");
        btn.disabled = true;
        btn.textContent = "查询中...";
        try {
            const selected = getVisibleSelectedIds();
            const body = selected.length > 0 ? { account_ids: selected } : {};
            const res = await apiFetch("/panel/accounts/quota/refresh-all", { method: "POST", body });
            if ((res.total || 0) === 0) {
                showToast("没有可查询额度的就绪账号", "info");
            } else {
                const okCount = Number(res.succeeded || 0);
                const failCount = Number(res.failed || 0);
                const sev = okCount === 0 ? "error" : (failCount > 0 ? "info" : "success");
                showToast(
                    "批量查额度完成：成功 " + okCount + " / " + res.total +
                    (failCount > 0 ? "（失败 " + failCount + "）" : ""),
                    sev
                );
            }
            loadAccounts();
        } catch (err) {
            showToast("批量查额度失败: " + err.message, "error");
        } finally {
            btn.disabled = false;
            btn.textContent = "批量查额度";
        }
    }

    // -----------------------------------------------------------------
    // Per-Account Message Test Modal (消息测试)
    // -----------------------------------------------------------------
    function renderTestMsgModelOptions(modelList) {
        const sel = $("testMsgModelSelect");
        if (!sel) return;
        const prevVal = sel.value;
        sel.replaceChildren();
        const defaults = [
            "gemini-4-carbon-low",
            "gemini-4-neon-low",
            "gemini-4-hydrogen-low",
            "claude-sonnet-5-5-low",
            "claude-opus-5-5-low",
        ];
        const ids = [];
        const seen = new Set();
        (Array.isArray(modelList) ? modelList : []).forEach((m) => {
            const mid = typeof m === "string" ? m : String((m && (m.modelId || m.id)) || "").trim();
            if (mid && !seen.has(mid)) {
                seen.add(mid);
                ids.push(mid);
            }
        });
        defaults.forEach((d) => {
            if (!seen.has(d)) {
                seen.add(d);
                ids.push(d);
            }
        });

        ids.forEach((mid) => {
            const opt = document.createElement("option");
            opt.value = mid;
            opt.textContent = mid;
            sel.appendChild(opt);
        });
        if (prevVal && seen.has(prevVal)) {
            sel.value = prevVal;
        } else if (seen.has(state.defaultModel)) {
            sel.value = state.defaultModel;
        }
    }

    async function ensureTestMsgModelsLoaded() {
        renderTestMsgModelOptions(state.cachedModels);
        if (state.cachedModels.length > 0) return;
        try {
            const data = await apiFetch("/panel/models");
            if (Array.isArray(data.models) && data.models.length > 0) {
                state.cachedModels = data.models;
                renderTestMsgModelOptions(state.cachedModels);
            }
        } catch (_) {
            // Keep default fallback options cleanly if models endpoint is unavailable
        }
    }

    function abortPendingTestMsg() {
        if (state.testMsgAbort) {
            try {
                state.testMsgAbort.abort();
            } catch (_) {}
            state.testMsgAbort = null;
        }
    }

    function openTestMsgModal(acct) {
        abortPendingTestMsg();
        state.testMsgSeq += 1;
        $("testMsgAccountId").value = acct.account_id;
        $("testMsgModalTitle").textContent = "消息测试 · slot-" + acct.account_id;
        const emailPart = acct.email || "未识别邮箱";
        const statePart = acct.enabled ? "已启用" : "已禁用（独立临时进程测试）";
        const tierPart = acct.tier_name ? " · " + acct.tier_name : "";
        $("testMsgAccountMeta").textContent = emailPart + " · " + statePart + tierPart;
        $("testMsgModelCustom").value = "";
        if (!$("testMsgPromptInput").value.trim()) {
            $("testMsgPromptInput").value = "请只回复 OK";
        }
        $("testMsgResultWrap").classList.add("hidden");
        $("testMsgErrorBox").classList.add("hidden");
        $("testMsgReplyWrap").classList.add("hidden");
        $("testMsgThoughtWrap").classList.add("hidden");
        $("copyTestMsgReplyBtn").classList.add("hidden");
        $("testMsgUsageStrip").classList.add("hidden");
        const sendBtn = $("sendTestMsgBtn");
        sendBtn.disabled = false;
        sendBtn.textContent = "发送测试消息";
        $("testMsgModal").classList.remove("hidden");
        ensureTestMsgModelsLoaded();
    }

    function closeTestMsgModal() {
        abortPendingTestMsg();
        state.testMsgSeq += 1;
        $("testMsgModal").classList.add("hidden");
    }

    async function handleRunTestMessage() {
        const acctId = $("testMsgAccountId").value.trim();
        if (!acctId) return;
        const customModel = $("testMsgModelCustom").value.trim();
        const selectedModel = $("testMsgModelSelect").value || state.defaultModel;
        const model = customModel || selectedModel;
        const message = $("testMsgPromptInput").value.trim() || "请只回复 OK";

        abortPendingTestMsg();
        const controller = typeof AbortController === "function" ? new AbortController() : null;
        state.testMsgAbort = controller;
        const mySeq = ++state.testMsgSeq;
        const sendBtn = $("sendTestMsgBtn");
        sendBtn.disabled = true;
        sendBtn.textContent = "发送中...";

        const resultWrap = $("testMsgResultWrap");
        const statusPill = $("testMsgStatusPill");
        const latencyBadge = $("testMsgLatencyBadge");
        const modelBadge = $("testMsgModelBadge");
        const usageStrip = $("testMsgUsageStrip");
        const errBox = $("testMsgErrorBox");
        const replyWrap = $("testMsgReplyWrap");
        const replyPre = $("testMsgReplyText");
        const thoughtWrap = $("testMsgThoughtWrap");
        const thoughtPre = $("testMsgThoughtText");
        const copyBtn = $("copyTestMsgReplyBtn");

        resultWrap.classList.remove("hidden");
        statusPill.className = "pill info";
        statusPill.textContent = "正在通过 slot-" + acctId + " 请求模型...";
        latencyBadge.textContent = "...";
        modelBadge.textContent = model;
        usageStrip.classList.add("hidden");
        usageStrip.replaceChildren();
        errBox.classList.add("hidden");
        errBox.textContent = "";
        replyWrap.classList.add("hidden");
        replyPre.textContent = "";
        thoughtWrap.classList.add("hidden");
        thoughtWrap.open = false;
        thoughtPre.textContent = "";
        copyBtn.classList.add("hidden");

        try {
            const headers = { "Content-Type": "application/json" };
            if (state.token) headers["Authorization"] = "Bearer " + state.token;
            const resp = await fetch("/panel/accounts/" + encodeURIComponent(acctId) + "/test-message", {
                method: "POST",
                headers,
                body: JSON.stringify({ model, message, timeout: 60 }),
                signal: controller ? controller.signal : undefined,
            });
            let data = {};
            try {
                data = await resp.json();
            } catch (_) {}
            if (resp.status === 401) {
                state.token = "";
                sessionStorage.removeItem(TOKEN_KEY);
                closeTestMsgModal();
                showLoginView();
                throw new Error(data.detail || "登录已失效，请重新登录");
            }
            if (mySeq !== state.testMsgSeq) return;

            const latencyStr = (data.latency_ms != null ? data.latency_ms : "-") + "ms";
            latencyBadge.textContent = latencyStr;
            modelBadge.textContent = data.model || model;

            if (resp.ok && data.success) {
                statusPill.className = "pill success";
                statusPill.textContent = "回复成功" + (data.tier_name ? " · " + data.tier_name : "");

                const u = data.usage || {};
                const pDet = u.prompt_tokens_details || {};
                const cDet = u.completion_tokens_details || {};
                const chips = [
                    "Prompt " + formatTokens(u.prompt_tokens),
                    "Cached " + formatTokens(pDet.cached_tokens),
                    "Output " + formatTokens(u.completion_tokens),
                ];
                if (cDet.reasoning_tokens) chips.push("Thought " + formatTokens(cDet.reasoning_tokens));
                chips.forEach((txt) => {
                    const sp = document.createElement("span");
                    sp.className = "test-msg-usage-chip";
                    sp.textContent = txt;
                    usageStrip.appendChild(sp);
                });
                usageStrip.classList.remove("hidden");

                replyPre.textContent = data.reply || "(模型返回空文本)";
                replyWrap.classList.remove("hidden");
                if (data.reply) copyBtn.classList.remove("hidden");

                if (data.thought) {
                    thoughtPre.textContent = data.thought;
                    thoughtWrap.classList.remove("hidden");
                }
                showToast("slot-" + acctId + " 消息测试通过 (" + latencyStr + ")", "success");
            } else {
                const errMsg = data.error || data.detail || ("HTTP " + resp.status);
                statusPill.className = "pill danger";
                statusPill.textContent = "测试失败";
                errBox.textContent = errMsg;
                errBox.classList.remove("hidden");
                showToast("slot-" + acctId + " 消息测试失败: " + errMsg, "error");
            }
            loadAccounts();
        } catch (err) {
            if (mySeq !== state.testMsgSeq) return;
            statusPill.className = "pill danger";
            statusPill.textContent = "请求异常";
            errBox.textContent = err.message || "网络异常";
            errBox.classList.remove("hidden");
            showToast("slot-" + acctId + " 消息测试异常: " + err.message, "error");
        } finally {
            if (state.testMsgAbort === controller) {
                state.testMsgAbort = null;
            }
            if (mySeq === state.testMsgSeq) {
                sendBtn.disabled = false;
                sendBtn.textContent = "发送测试消息";
            }
        }
    }

    function openEditModal(acct) {
        $("editAccountId").value = acct.account_id;
        $("editLabelInput").value = acct.label || "";
        $("editProxyInput").value = "";
        $("editClearProxy").checked = false;
        $("editProxyInput").placeholder = acct.proxy_url_masked
            ? "当前: " + acct.proxy_url_masked + "（留空保留现有代理）"
            : "http://127.0.0.1:7897（留空保留直连/全局）";
        $("editModal").classList.remove("hidden");
    }

    function closeEditModal() {
        $("editModal").classList.add("hidden");
    }

    async function handleSaveEdit() {
        const accountId = $("editAccountId").value;
        const body = { label: $("editLabelInput").value.trim() };
        if ($("editClearProxy").checked) body.proxy_url = "";
        else if ($("editProxyInput").value.trim()) body.proxy_url = $("editProxyInput").value.trim();
        try {
            await apiFetch("/panel/accounts/" + encodeURIComponent(accountId), { method: "PATCH", body });
            closeEditModal();
            showToast("已更新 slot-" + accountId, "success");
            loadAccounts();
        } catch (err) {
            showToast("保存失败: " + err.message, "error");
        }
    }

    // -----------------------------------------------------------------
    // Tab 3: AGW Call Statistics Dashboard
    // -----------------------------------------------------------------
    function renderHourlyChart(buckets) {
        const wrap = $("statsHourlyChart");
        wrap.replaceChildren();
        const items = Array.isArray(buckets) ? buckets : [];
        if (items.length === 0) {
            const emp = document.createElement("div");
            emp.className = "empty-state";
            emp.textContent = "暂无小时趋势数据";
            wrap.appendChild(emp);
            return;
        }
        const maxVal = Math.max(1, ...items.map((it) => Number(it.total || 0)));
        items.forEach((it) => {
            const total = Number(it.total || 0);
            const errors = Number(it.errors || 0);
            const tokens = Number(it.tokens || 0);
            const col = document.createElement("div");
            col.className = "chart-col";
            col.title = (it.hour_key || it.label || "") + " · 调用 " + total + "（报错 " + errors + "）· Token " + formatTokens(tokens);

            const val = document.createElement("div");
            val.className = "chart-val";
            val.textContent = total > 0 ? String(total) : "";

            const barWrap = document.createElement("div");
            barWrap.className = "chart-bar-wrap";
            const bar = document.createElement("div");
            bar.className = "chart-bar" + (total === 0 ? " is-zero" : "");
            const pct = total > 0 ? Math.max(4, Math.round((total / maxVal) * 100)) : 2;
            bar.style.height = pct + "%";
            barWrap.appendChild(bar);

            const lbl = document.createElement("div");
            lbl.className = "chart-lbl";
            lbl.textContent = it.short_label || (it.label || "").slice(0, 2);

            col.appendChild(val);
            col.appendChild(barWrap);
            col.appendChild(lbl);
            wrap.appendChild(col);
        });
    }

    function renderModelsTable(models) {
        const wrap = $("statsModelsBody");
        wrap.replaceChildren();
        const items = Array.isArray(models) ? models : [];
        if (items.length === 0) {
            const emp = document.createElement("div");
            emp.className = "empty-dashed";
            emp.textContent = "今日暂无模型调用记录";
            wrap.appendChild(emp);
            return;
        }
        const tableWrap = document.createElement("div");
        tableWrap.className = "data-table-wrap";
        const table = document.createElement("table");
        table.className = "data-table";

        const thead = document.createElement("thead");
        const hr = document.createElement("tr");
        [
            ["模型", ""],
            ["调用数", "num"],
            ["成功率", "num"],
            ["输入 Tokens（含缓存）", "num"],
            ["输出 Tokens（含思考）", "num"],
            ["费用 (USD)", "num"],
        ].forEach(([txt, cls]) => {
            const th = document.createElement("th");
            if (cls) th.className = cls;
            th.textContent = txt;
            hr.appendChild(th);
        });
        thead.appendChild(hr);
        table.appendChild(thead);

        const tbody = document.createElement("tbody");
        items.forEach((m) => {
            const tr = document.createElement("tr");

            const tdModel = document.createElement("td");
            const barCell = document.createElement("div");
            barCell.className = "model-bar-cell";
            const nameSpan = document.createElement("span");
            nameSpan.className = "mono-cell";
            nameSpan.textContent = m.model || "-";
            const track = document.createElement("div");
            track.className = "model-share-track";
            const fill = document.createElement("div");
            fill.className = "model-share-fill";
            const share = Math.max(0, Math.min(100, Number(m.share_percent || 0)));
            fill.style.width = share + "%";
            track.appendChild(fill);
            barCell.appendChild(nameSpan);
            barCell.appendChild(track);
            tdModel.appendChild(barCell);
            tr.appendChild(tdModel);

            const tdTot = document.createElement("td");
            tdTot.className = "num";
            tdTot.textContent = String(m.total || 0);
            if (m.errors > 0) {
                const sub = document.createElement("span");
                sub.className = "sub-muted text-err";
                sub.textContent = "错 " + m.errors;
                tdTot.appendChild(sub);
            }
            tr.appendChild(tdTot);

            const tdRate = document.createElement("td");
            tdRate.className = "num " + (Number(m.success_rate || 0) >= 95 ? "text-ok" : "text-warn");
            tdRate.textContent = Number(m.success_rate || 0).toFixed(1) + "%";
            tr.appendChild(tdRate);

            const tdIn = document.createElement("td");
            tdIn.className = "num";
            tdIn.textContent = formatTokens(m.input_tokens);
            if (m.cached_tokens > 0) {
                const sub = document.createElement("span");
                sub.className = "sub-muted";
                sub.textContent = "缓存 " + formatTokens(m.cached_tokens);
                tdIn.appendChild(sub);
            }
            tr.appendChild(tdIn);

            const tdOut = document.createElement("td");
            tdOut.className = "num";
            tdOut.textContent = formatTokens(m.output_tokens);
            if (m.thought_tokens > 0) {
                const sub = document.createElement("span");
                sub.className = "sub-muted";
                sub.textContent = "思考 " + formatTokens(m.thought_tokens);
                tdOut.appendChild(sub);
            }
            tr.appendChild(tdOut);

            const tdQu = document.createElement("td");
            tdQu.className = "num";
            tdQu.textContent = formatUsd(m.cost_usd, 4);
            tr.appendChild(tdQu);

            tbody.appendChild(tr);
        });
        table.appendChild(tbody);
        tableWrap.appendChild(table);
        wrap.appendChild(tableWrap);
    }

    function renderQuotaHealth(qh) {
        const d = qh || {};
        $("quotaLt1h").textContent = String(d.lt_1h || 0);
        $("quota1to5h").textContent = String(d.h1_to_5h || 0);
        $("quotaGt5h").textContent = String(d.gt_5h || 0);
        $("quotaLimitedTotal").textContent = String(d.total_limited || 0);

        const banner = $("quotaHealthBanner");
        const tableWrap = $("quotaHealthTableWrap");
        tableWrap.replaceChildren();
        const rows = Array.isArray(d.rows) ? d.rows : [];
        if (rows.length === 0 && (d.error_accounts || 0) === 0) {
            banner.className = "status-banner success";
            banner.textContent = "所有账号状态正常，当前无模型冷却";
            banner.classList.remove("hidden");
            tableWrap.classList.add("hidden");
            return;
        }
        if (rows.length === 0 && (d.error_accounts || 0) > 0) {
            banner.className = "status-banner warn";
            banner.textContent = "当前无配额耗尽冷却，但有 " + d.error_accounts + " 个启用账号存在最近报错";
            banner.classList.remove("hidden");
            tableWrap.classList.add("hidden");
            return;
        }

        if ((d.error_accounts || 0) > 0) {
            banner.className = "status-banner warn";
            banner.textContent = "另有 " + d.error_accounts + " 个启用账号存在最近报错，请在凭证页查看详情";
            banner.classList.remove("hidden");
        } else {
            banner.classList.add("hidden");
        }
        tableWrap.classList.remove("hidden");
        const table = document.createElement("table");
        table.className = "data-table";
        const thead = document.createElement("thead");
        const hr = document.createElement("tr");
        [["受限模型组", ""], ["<1h", "ctr text-ok"], ["1~5h", "ctr text-warn"], [">5h", "ctr text-err"]].forEach(([t, cls]) => {
            const th = document.createElement("th");
            if (cls) th.className = cls;
            th.textContent = t;
            hr.appendChild(th);
        });
        thead.appendChild(hr);
        table.appendChild(thead);

        const tbody = document.createElement("tbody");
        rows.forEach((r) => {
            const tr = document.createElement("tr");
            [
                [r.group || "-", ""],
                [String(r.lt_1h || 0), "ctr text-ok"],
                [String(r.h1_to_5h || 0), "ctr text-warn"],
                [String(r.gt_5h || 0), "ctr text-err"],
            ].forEach(([txt, cls]) => {
                const td = document.createElement("td");
                if (cls) td.className = cls;
                td.textContent = txt;
                tr.appendChild(td);
            });
            tbody.appendChild(tr);
        });
        table.appendChild(tbody);
        tableWrap.appendChild(table);
    }

    function renderAccountConsumption(data) {
        const sum = (data && data.summary) || {};
        const strip = $("accountConsumptionSummary");
        strip.replaceChildren();
        const chips = [
            ["活跃账号", String(sum.active_accounts || 0)],
            ["总费用", formatUsd(sum.total_cost_usd, 4)],
            ["总 Token", formatTokens(sum.total_tokens)],
            ["缓存命中", formatTokens(sum.cached_tokens)],
            ["思考 Token", formatTokens(sum.thought_tokens)],
        ];
        chips.forEach(([label, val]) => {
            const chip = document.createElement("span");
            chip.className = "consumption-chip";
            const t = document.createTextNode(label + " ");
            const strong = document.createElement("strong");
            strong.textContent = val;
            chip.appendChild(t);
            chip.appendChild(strong);
            strip.appendChild(chip);
        });

        const body = $("accountConsumptionBody");
        body.replaceChildren();
        const rows = Array.isArray(data && data.accounts) ? data.accounts : [];
        if (rows.length === 0) {
            const emp = document.createElement("div");
            emp.className = "empty-dashed";
            emp.textContent = "当前筛选下暂无账号消耗记录";
            body.appendChild(emp);
            return;
        }

        const tableWrap = document.createElement("div");
        tableWrap.className = "data-table-wrap";
        const table = document.createElement("table");
        table.className = "data-table";
        const thead = document.createElement("thead");
        const hr = document.createElement("tr");
        [
            ["账号 / 通道", ""],
            ["请求 / 报错", "num"],
            ["输入（缓存）", "num"],
            ["输出（思考）", "num"],
            ["费用 (USD)", "num"],
            ["主要模型", ""],
        ].forEach(([txt, cls]) => {
            const th = document.createElement("th");
            if (cls) th.className = cls;
            th.textContent = txt;
            hr.appendChild(th);
        });
        thead.appendChild(hr);
        table.appendChild(thead);

        const tbody = document.createElement("tbody");
        rows.forEach((r) => {
            const tr = document.createElement("tr");

            const tdAcct = document.createElement("td");
            const topLine = document.createElement("div");
            topLine.style.display = "flex";
            topLine.style.alignItems = "center";
            topLine.style.gap = "6px";
            const protoPill = document.createElement("span");
            protoPill.className = "pill " + (r.protocol === "anthropic" ? "warn" : r.protocol === "gemini" ? "success" : "info");
            protoPill.textContent = r.protocol === "anthropic" ? "Anthropic" : r.protocol === "gemini" ? "Gemini" : "OpenAI";
            const nameSpan = document.createElement("span");
            nameSpan.className = "mono-cell";
            nameSpan.textContent = "slot-" + r.account_id + (r.label && r.label !== r.account_id ? " (" + r.label + ")" : "");
            topLine.appendChild(protoPill);
            topLine.appendChild(nameSpan);
            tdAcct.appendChild(topLine);
            if (r.email) {
                const em = document.createElement("span");
                em.className = "sub-muted";
                em.textContent = r.email;
                tdAcct.appendChild(em);
            }
            tr.appendChild(tdAcct);

            const tdReq = document.createElement("td");
            tdReq.className = "num";
            tdReq.textContent = String(r.requests || 0) + " / " + String(r.errors || 0);
            tr.appendChild(tdReq);

            const tdIn = document.createElement("td");
            tdIn.className = "num";
            tdIn.textContent = formatTokens(r.input_tokens);
            const subC = document.createElement("span");
            subC.className = "sub-muted";
            subC.textContent = "缓存 " + formatTokens(r.cached_tokens);
            tdIn.appendChild(subC);
            tr.appendChild(tdIn);

            const tdOut = document.createElement("td");
            tdOut.className = "num";
            tdOut.textContent = formatTokens(r.output_tokens);
            const subT = document.createElement("span");
            subT.className = "sub-muted";
            subT.textContent = "思考 " + formatTokens(r.thought_tokens);
            tdOut.appendChild(subT);
            tr.appendChild(tdOut);

            const tdQu = document.createElement("td");
            tdQu.className = "num";
            tdQu.textContent = formatUsd(r.cost_usd, 4);
            tr.appendChild(tdQu);

            const tdMod = document.createElement("td");
            const topMods = Array.isArray(r.top_models) ? r.top_models : [];
            tdMod.className = "mono-cell";
            tdMod.textContent = topMods.map((m) => m.model + " (" + m.total + ")").join(", ") || "-";
            tr.appendChild(tdMod);

            tbody.appendChild(tr);
        });
        table.appendChild(tbody);
        tableWrap.appendChild(table);
        body.appendChild(tableWrap);
    }

    async function loadAccountConsumption() {
        const seq = ++state.consumptionSeq;
        try {
            const scope = $("statsAccountScope").value || "today";
            const protocol = $("statsAccountProtocol").value || "all";
            const data = await apiFetch(
                "/panel/stats/accounts?scope=" + encodeURIComponent(scope) + "&protocol=" + encodeURIComponent(protocol)
            );
            if (seq !== state.consumptionSeq) return;
            renderAccountConsumption(data);
        } catch (err) {
            if (seq !== state.consumptionSeq) return;
            showToast("加载账号消耗统计失败: " + err.message, "error");
        }
    }

    async function loadStatsAll() {
        const seq = ++state.statsSeq;
        try {
            const [st] = await Promise.all([apiFetch("/panel/stats"), loadAccountConsumption()]);
            if (seq !== state.statsSeq) return;
            const datePart = st.date_display ? "（" + st.date_display + "）" : "";
            $("statsDateTitle").textContent = "调用统计" + datePart;
            $("statTotalCalls").textContent = String(st.total || 0);
            $("statSuccessCalls").textContent = String(st.success || 0);
            $("statErrorCalls").textContent = String(st.errors || 0);
            $("statInputTokens").textContent = formatTokens(st.input_tokens);
            $("statInputTokens").title = Number(st.input_tokens || 0).toLocaleString("en-US") + " tokens";
            $("statOutputTokens").textContent = formatTokens(st.output_tokens);
            $("statOutputTokens").title = Number(st.output_tokens || 0).toLocaleString("en-US") + " tokens";
            const costNum = Number(st.cost_usd || 0);
            $("statQuotaUnits").textContent = formatUsd(costNum);
            $("statQuotaUnits").title = "$" + (Number.isFinite(costNum) && costNum > 0 ? costNum : 0).toFixed(6) + " USD";

            renderQuotaHealth(st.quota_health);
            renderHourlyChart(st.hourly_24h);
            renderModelsTable(st.models);
        } catch (err) {
            if (seq !== state.statsSeq) return;
            showToast("加载调用统计失败: " + err.message, "error");
        }
    }

    // -----------------------------------------------------------------
    // Tab 4: Logs & Tab 5: Overview / Config / Prompt Protection
    // -----------------------------------------------------------------
    const PROMPT_SETTINGS_INPUT_IDS = [
        "psWafRewrite",
        "psSanitizeTools",
        "psClientIdentityMode",
        "psClientIdentityKeywords",
        "psCustomWafRules",
    ];

    function setPromptSettingsBusy(busy) {
        state.promptSettingsBusy = busy;
        const saveBtn = $("savePromptSettingsBtn");
        const resetBtn = $("resetPromptSettingsBtn");
        if (saveBtn) saveBtn.disabled = busy;
        if (resetBtn) resetBtn.disabled = busy;
    }

    function renderPromptSettings(data, force) {
        if (!force && (state.promptSettingsDirty || state.promptSettingsBusy)) return;
        const s = (data && data.settings) || {};
        if ($("psWafRewrite")) $("psWafRewrite").checked = Boolean(s.waf_rewrite_enabled);
        if ($("psSanitizeTools")) $("psSanitizeTools").checked = Boolean(s.sanitize_tools_description);
        if ($("psClientIdentityMode")) $("psClientIdentityMode").value = s.client_identity_mode || "rewrite";
        if ($("psClientIdentityKeywords")) $("psClientIdentityKeywords").value = s.client_identity_keywords || "";
        if ($("psCustomWafRules")) $("psCustomWafRules").value = s.waf_rewrite_custom_rules || "";
        state.promptSettingsLoaded = true;
        state.promptSettingsDirty = false;
        const badge = $("promptSettingsBadge");
        if (badge) {
            const hasOvr = Boolean(data && data.has_override);
            badge.textContent = hasOvr ? "已启用面板热配置" : "环境默认";
            badge.className = "pill " + (hasOvr ? "info" : "neutral");
        }
    }

    async function handleSavePromptSettings() {
        if (state.promptSettingsBusy) return;
        if (!state.promptSettingsLoaded) {
            showToast("提示词清理配置尚未加载完成，请先点击刷新总览", "error");
            return;
        }
        const btn = $("savePromptSettingsBtn");
        setPromptSettingsBusy(true);
        btn.textContent = "保存中...";
        try {
            const payload = {
                waf_rewrite_enabled: $("psWafRewrite").checked,
                sanitize_tools_description: $("psSanitizeTools").checked,
                client_identity_mode: $("psClientIdentityMode").value,
                client_identity_keywords: $("psClientIdentityKeywords").value.trim(),
                waf_rewrite_custom_rules: $("psCustomWafRules").value.trim(),
            };
            const data = await apiFetch("/panel/prompt-settings", {
                method: "PUT",
                body: payload,
            });
            renderPromptSettings(data, true);
            showToast("提示词清理配置已保存并立即生效", "success");
            loadOverview();
        } catch (err) {
            showToast("保存失败: " + err.message, "error");
        } finally {
            setPromptSettingsBusy(false);
            btn.textContent = "保存并立即生效";
        }
    }

    async function handleResetPromptSettings() {
        if (state.promptSettingsBusy) return;
        if (!window.confirm("确定恢复为环境变量默认配置吗？")) return;
        setPromptSettingsBusy(true);
        try {
            const data = await apiFetch("/panel/prompt-settings/reset", { method: "POST" });
            renderPromptSettings(data, true);
            showToast("已恢复环境变量默认配置", "info");
            loadOverview();
        } catch (err) {
            showToast("恢复默认失败: " + err.message, "error");
        } finally {
            setPromptSettingsBusy(false);
        }
    }

    const SESSION_POLICY_INPUT_IDS = [
        "sessionReuseSelect",
        "accountStickyModeSelect",
        "idleSessionTtlInput",
        "resumeSessionTtlInput",
        "toolWaitTimeoutInput",
        "accountStickyTtlInput",
        "maxIdleSessionsInput",
        "minAvailMemMibInput",
        "allowThoughtInplaceChk",
        "persistSessionIndexChk",
        "retireOnCompactionChk",
    ];

    const SESSION_PROFILE_LABELS = {
        standard: ["标准原版", "neutral"],
        hybrid: ["均衡缓存", "info"],
        pinned: ["固定单会话", "success"],
        custom: ["自定义", "warn"],
    };

    function setSessionSettingsBusy(busy) {
        state.sessionSettingsBusy = busy;
        [
            "saveSessionSettingsBtn",
            "resetSessionSettingsBtn",
            "flushIdleSessionsBtn",
            "spPresetStandardBtn",
            "spPresetHybridBtn",
            "spPresetPinnedBtn",
        ].forEach((id) => {
            const el = $(id);
            if (el) el.disabled = busy;
        });
    }

    function renderSessionCacheStats(sess) {
        const line = $("sessionCacheStatsLine");
        if (!line || !sess) return;
        const c = sess.cache || {};
        line.textContent =
            "热命中 " + (c.mem_hit || 0) +
            " · 恢复 " + (c.resume_hit || 0) +
            " · 粘性同号 " + (c.sticky_cold_hit || 0) +
            " · 冷建 " + (c.cold_miss || 0) +
            " · 压缩退休 " + (c.compaction_retired || 0) +
            " | IDLE " + (sess.idle || 0) +
            " · 可恢复 " + (sess.resumable_refs || 0) +
            " · 粘性 " + (sess.sticky_bindings || 0);
    }

    function applySessionPolicyToInputs(s) {
        if ($("sessionReuseSelect")) $("sessionReuseSelect").value = s.session_reuse || "hybrid";
        if ($("accountStickyModeSelect")) $("accountStickyModeSelect").value = s.account_sticky_mode || "prefer";
        if ($("idleSessionTtlInput")) $("idleSessionTtlInput").value = String(s.idle_session_ttl ?? 180);
        if ($("resumeSessionTtlInput")) $("resumeSessionTtlInput").value = String(s.resume_session_ttl ?? 86400);
        if ($("toolWaitTimeoutInput")) $("toolWaitTimeoutInput").value = String(s.tool_wait_timeout ?? 300);
        if ($("accountStickyTtlInput")) $("accountStickyTtlInput").value = String(s.account_sticky_ttl ?? 86400);
        if ($("maxIdleSessionsInput")) $("maxIdleSessionsInput").value = String(s.max_idle_sessions ?? 0);
        if ($("minAvailMemMibInput")) $("minAvailMemMibInput").value = String(s.min_available_memory_mib ?? 512);
        if ($("allowThoughtInplaceChk")) $("allowThoughtInplaceChk").checked = Boolean(s.allow_thought_inplace_switch);
        if ($("persistSessionIndexChk")) $("persistSessionIndexChk").checked = Boolean(s.persist_session_index);
        if ($("retireOnCompactionChk")) $("retireOnCompactionChk").checked = Boolean(s.retire_on_compaction);
    }

    function renderSessionSettings(data, force) {
        if (data && data.presets) state.sessionPolicyPresets = data.presets;
        if (data && data.sessions) renderSessionCacheStats(data.sessions);
        if (!force && (state.sessionSettingsDirty || state.sessionSettingsBusy)) return;
        const s = (data && data.settings) || {};
        applySessionPolicyToInputs(s);
        state.sessionSettingsLoaded = true;
        state.sessionSettingsDirty = false;
        const prof = s.profile || "custom";
        const badge = $("sessionPolicyBadge");
        if (badge) {
            const pair = SESSION_PROFILE_LABELS[prof] || ["自定义", "neutral"];
            const suffix = data && data.has_override ? " · 热配置" : " · 默认";
            badge.textContent = pair[0] + suffix;
            badge.className = "pill " + pair[1];
        }
        [
            ["spPresetStandardBtn", "standard"],
            ["spPresetHybridBtn", "hybrid"],
            ["spPresetPinnedBtn", "pinned"],
        ].forEach(([id, key]) => {
            const btn = $(id);
            if (btn) btn.classList.toggle("active", prof === key);
        });
    }

    async function handleSelectSessionPreset(presetName) {
        if (state.sessionSettingsBusy) return;
        setSessionSettingsBusy(true);
        try {
            const data = await apiFetch("/panel/session-settings", {
                method: "PUT",
                body: { profile: presetName },
            });
            renderSessionSettings(data, true);
            const label = (SESSION_PROFILE_LABELS[presetName] && SESSION_PROFILE_LABELS[presetName][0]) || presetName;
            showToast("已切换会话模式为「" + label + "」并立即生效", "success");
            loadOverview();
        } catch (err) {
            showToast("切换会话模式失败: " + err.message, "error");
        } finally {
            setSessionSettingsBusy(false);
        }
    }

    async function handleSaveSessionSettings() {
        if (state.sessionSettingsBusy) return;
        if (!state.sessionSettingsLoaded) {
            showToast("会话缓存策略尚未加载完成，请先刷新总览", "error");
            return;
        }
        const readRequiredNumber = (id, label) => {
            const el = $(id);
            const raw = el ? String(el.value).trim() : "";
            if (!raw) {
                throw new Error(label + " 不能为空");
            }
            const parsed = Number(raw);
            if (!Number.isFinite(parsed)) {
                throw new Error(label + " 必须是有效数字");
            }
            return parsed;
        };
        const btn = $("saveSessionSettingsBtn");
        setSessionSettingsBusy(true);
        if (btn) btn.textContent = "保存中...";
        try {
            const payload = {
                profile: "custom",
                session_reuse: $("sessionReuseSelect").value,
                account_sticky_mode: $("accountStickyModeSelect").value,
                idle_session_ttl: readRequiredNumber("idleSessionTtlInput", "IDLE 驻留 TTL"),
                resume_session_ttl: readRequiredNumber("resumeSessionTtlInput", "磁盘 Resume TTL"),
                tool_wait_timeout: readRequiredNumber("toolWaitTimeoutInput", "工具挂起超时"),
                account_sticky_ttl: readRequiredNumber("accountStickyTtlInput", "账号粘性 TTL"),
                max_idle_sessions: readRequiredNumber("maxIdleSessionsInput", "最大 IDLE 驻留数"),
                min_available_memory_mib: readRequiredNumber("minAvailMemMibInput", "低内存软降级水位"),
                allow_thought_inplace_switch: $("allowThoughtInplaceChk").checked,
                persist_session_index: $("persistSessionIndexChk").checked,
                retire_on_compaction: $("retireOnCompactionChk").checked,
            };
            const data = await apiFetch("/panel/session-settings", {
                method: "PUT",
                body: payload,
            });
            renderSessionSettings(data, true);
            showToast("会话缓存策略已保存并立即生效", "success");
            loadOverview();
        } catch (err) {
            showToast("保存会话策略失败: " + err.message, "error");
        } finally {
            setSessionSettingsBusy(false);
            if (btn) btn.textContent = "保存并立即生效";
        }
    }

    async function handleResetSessionSettings() {
        if (state.sessionSettingsBusy) return;
        if (!window.confirm("确定将会话缓存与固定模式恢复为环境变量默认值吗？")) return;
        setSessionSettingsBusy(true);
        try {
            const data = await apiFetch("/panel/session-settings/reset", { method: "POST" });
            renderSessionSettings(data, true);
            showToast("已恢复会话策略默认配置", "info");
            loadOverview();
        } catch (err) {
            showToast("恢复默认失败: " + err.message, "error");
        } finally {
            setSessionSettingsBusy(false);
        }
    }

    async function handleFlushIdleSessions() {
        if (state.sessionSettingsBusy) return;
        setSessionSettingsBusy(true);
        try {
            const data = await apiFetch("/panel/sessions/flush-idle", {
                method: "POST",
                body: { include_resumable: false, include_sticky: false },
            });
            if (data && data.sessions) renderSessionCacheStats(data.sessions);
            const cnt = (data && data.flushed && data.flushed.closed_idle) || 0;
            showToast("已释放 " + cnt + " 个空闲 IDLE 会话（运行中/挂起工具会话不受影响）", "info");
            loadOverview();
        } catch (err) {
            showToast("释放空闲会话失败: " + err.message, "error");
        } finally {
            setSessionSettingsBusy(false);
        }
    }

    function renderApiTokens(data) {
        const tbody = $("apiTokensTableBody");
        const badge = $("apiTokensSummaryBadge");
        const tokens = (data && Array.isArray(data.tokens)) ? data.tokens : [];
        if (badge) {
            badge.textContent = tokens.length + " 个子令牌";
            badge.className = "pill " + (tokens.length > 0 ? "info" : "neutral");
        }
        if (!tbody) return;
        tbody.replaceChildren();
        if (tokens.length === 0) {
            const tr = document.createElement("tr");
            const td = document.createElement("td");
            td.colSpan = 5;
            td.className = "empty-state";
            td.textContent = "暂无子令牌，当前所有请求使用主密钥鉴权。";
            tr.appendChild(td);
            tbody.appendChild(tr);
            return;
        }
        tokens.forEach((tok) => {
            const tr = document.createElement("tr");

            const tdName = document.createElement("td");
            tdName.textContent = tok.name || tok.token_id;
            tr.appendChild(tdName);

            const tdKey = document.createElement("td");
            const keyWrap = document.createElement("div");
            keyWrap.className = "token-key-cell";
            const code = document.createElement("code");
            code.textContent = tok.key_masked || "***";
            const copyBtn = document.createElement("button");
            copyBtn.type = "button";
            copyBtn.className = "chip-btn";
            copyBtn.textContent = "复制密钥";
            copyBtn.addEventListener("click", async () => {
                copyBtn.disabled = true;
                try {
                    const res = await apiFetch("/panel/tokens/" + encodeURIComponent(tok.token_id) + "/reveal", {
                        method: "POST",
                    });
                    if (res && res.key) {
                        await copyText(res.key, "令牌「" + (tok.name || tok.token_id) + "」密钥", {
                            allowPromptFallback: true,
                        });
                    }
                } catch (err) {
                    showToast("读取令牌密钥失败: " + err.message, "error");
                } finally {
                    copyBtn.disabled = false;
                }
            });
            keyWrap.appendChild(code);
            keyWrap.appendChild(copyBtn);
            tdKey.appendChild(keyWrap);
            tr.appendChild(tdKey);

            const tdState = document.createElement("td");
            const toggleBtn = document.createElement("button");
            toggleBtn.type = "button";
            toggleBtn.className = "pill " + (tok.enabled ? "success" : "neutral");
            toggleBtn.textContent = tok.enabled ? "启用中" : "已停用";
            toggleBtn.addEventListener("click", async () => {
                toggleBtn.disabled = true;
                try {
                    await apiFetch("/panel/tokens/" + encodeURIComponent(tok.token_id), {
                        method: "PATCH",
                        body: { enabled: !tok.enabled },
                    });
                    showToast("令牌状态已更新", "info");
                    await loadOverview();
                } catch (err) {
                    showToast("切换状态失败: " + err.message, "error");
                } finally {
                    toggleBtn.disabled = false;
                }
            });
            tdState.appendChild(toggleBtn);
            tr.appendChild(tdState);

            const tdHits = document.createElement("td");
            tdHits.textContent = Number(tok.session_requests || 0).toLocaleString("en-US");
            tr.appendChild(tdHits);

            const tdAct = document.createElement("td");
            const delBtn = document.createElement("button");
            delBtn.type = "button";
            delBtn.className = "btn btn-danger-soft btn-sm";
            delBtn.textContent = "删除";
            delBtn.addEventListener("click", async () => {
                if (!window.confirm("确定删除令牌「" + (tok.name || tok.token_id) + "」吗？删除后使用该密钥的渠道将立即失效。")) return;
                delBtn.disabled = true;
                try {
                    await apiFetch("/panel/tokens/" + encodeURIComponent(tok.token_id), { method: "DELETE" });
                    showToast("已删除令牌「" + (tok.name || tok.token_id) + "」", "info");
                    await loadOverview();
                } catch (err) {
                    showToast("删除失败: " + err.message, "error");
                } finally {
                    delBtn.disabled = false;
                }
            });
            tdAct.appendChild(delBtn);
            tr.appendChild(tdAct);

            tbody.appendChild(tr);
        });
    }

    async function handleCreateApiToken() {
        const nameEl = $("newTokenName");
        const keyEl = $("newTokenCustomKey");
        const btn = $("createApiTokenBtn");
        const name = (nameEl && nameEl.value.trim()) || "";
        if (!name) {
            showToast("请先输入令牌备注名称", "error");
            if (nameEl) nameEl.focus();
            return;
        }
        if (btn) btn.disabled = true;
        try {
            const res = await apiFetch("/panel/tokens", {
                method: "POST",
                body: {
                    name,
                    custom_key: (keyEl && keyEl.value.trim()) || "",
                },
            });
            if (nameEl) nameEl.value = "";
            if (keyEl) keyEl.value = "";
            if (res && res.raw_key) {
                await copyText(res.raw_key, "新令牌密钥（已自动复制）", {
                    allowPromptFallback: true,
                });
            } else {
                showToast("令牌已创建并立即生效", "success");
            }
            await loadOverview();
        } catch (err) {
            showToast("创建令牌失败: " + err.message, "error");
        } finally {
            if (btn) btn.disabled = false;
        }
    }

    async function loadOverview() {
        const seq = ++state.overviewSeq;
        try {
            const [ovRes, psRes, spRes, tokRes] = await Promise.allSettled([
                apiFetch("/panel/overview"),
                apiFetch("/panel/prompt-settings"),
                apiFetch("/panel/session-settings"),
                apiFetch("/panel/tokens"),
            ]);
            if (seq !== state.overviewSeq) return;
            if (psRes.status === "fulfilled") {
                renderPromptSettings(psRes.value, false);
            } else {
                showToast("加载提示词清理配置失败: " + psRes.reason.message, "error");
            }
            if (spRes.status === "fulfilled") {
                renderSessionSettings(spRes.value, false);
            } else {
                showToast("加载会话缓存策略失败: " + spRes.reason.message, "error");
            }
            if (tokRes.status === "fulfilled") {
                renderApiTokens(tokRes.value);
            } else {
                showToast("加载 API 令牌列表失败: " + tokRes.reason.message, "error");
            }
            if (ovRes.status !== "fulfilled") {
                throw ovRes.reason;
            }
            const data = ovRes.value;
            const rt = data.runtime || {};
            if (rt.default_model) {
                const tl = rt.default_thought_level ? "-" + rt.default_thought_level : "";
                const baseDef = String(rt.default_model);
                state.defaultModel = tl && !baseDef.endsWith(tl) ? baseDef + tl : baseDef;
            }
            const s = data.sessions || {};
            const ut = (data.accounts && data.accounts.usage_totals) || {};
            const grid = $("runtimeGrid");
            grid.replaceChildren();
            const entries = [
                ["网关版本", "v" + (data.version || "-")],
                ["监听地址", (rt.host || "-") + ":" + (rt.port || "-")],
                ["账号池模式", (data.accounts && data.accounts.mode) || "default_single"],
                ["活跃会话 (运行/挂起/空闲)", (s.running || 0) + " / " + (s.suspended_tool || 0) + " / " + (s.idle || 0)],
                ["会话复用模式", rt.session_reuse || "hybrid"],
                ["WAF 清洗 / 身份改写", (rt.waf_rewrite_enabled ? "开启" : "关闭") + " / " + (rt.client_identity_mode || "rewrite")],
                ["工具描述脱敏", rt.sanitize_tools_description ? "开启" : "关闭"],
                ["管理子令牌数", Number(rt.api_tokens_count || 0) + " 个"],
                ["流式默认回传 Usage", rt.always_stream_usage ? "已开启 (兼容 New-API)" : "仅按 stream_options"],
                ["反重力额度查询端点", rt.quota_api_url || "-"],
                ["累计 Token 总量", formatTokens(ut.total_tokens) + " (缓存 " + formatTokens(ut.cached_read_tokens) + ")"],
                ["隔离 HOME / 文件落盘", (rt.isolated_home ? "隔离" : "默认") + " / " + (rt.force_file_token_storage ? "强制文件" : "系统")],
                ["默认模型 / 思考", (rt.default_model || "-") + " / " + (rt.default_thought_level || "-")],
            ];
            entries.forEach(([k, v]) => {
                const item = document.createElement("div");
                item.className = "kv-item";
                const kEl = document.createElement("div");
                kEl.className = "kv-key";
                kEl.textContent = k;
                const vEl = document.createElement("div");
                vEl.className = "kv-val";
                vEl.textContent = String(v);
                item.appendChild(kEl);
                item.appendChild(vEl);
                grid.appendChild(item);
            });
        } catch (err) {
            if (seq !== state.overviewSeq) return;
            showToast("加载配置总览失败: " + err.message, "error");
        }
    }

    async function handleFetchModels() {
        const btn = $("fetchModelsBtn");
        btn.disabled = true;
        btn.textContent = "探测中...";
        try {
            const data = await apiFetch("/panel/models?refresh=true");
            const models = Array.isArray(data.models) ? data.models : [];
            state.cachedModels = models;
            const grid = $("modelsGrid");
            grid.replaceChildren();
            if (models.length === 0) {
                const empty = document.createElement("div");
                empty.className = "empty-state";
                empty.textContent = "未返回可用模型，请先登录至少一个测试账号。";
                grid.appendChild(empty);
                return;
            }
            models.forEach((m) => {
                const id = m.modelId || m.id || "";
                if (!id) return;
                const chip = document.createElement("button");
                chip.type = "button";
                chip.className = "model-chip";
                chip.textContent = id;
                chip.title = "点击复制模型 ID";
                chip.addEventListener("click", () => copyText(id, "模型 ID " + id));
                grid.appendChild(chip);
            });
            showToast("已拉取 " + models.length + " 个官方模型", "success");
        } catch (err) {
            showToast("拉取模型失败: " + err.message, "error");
        } finally {
            btn.disabled = false;
            btn.textContent = "拉取 / 刷新模型";
        }
    }

    function renderSnippets() {
        const base = window.location.origin;
        $("snippetOpenai").textContent = [
            "# New-API 渠道 Base URL: " + base + "  （或 " + base + "/antigravity）",
            "curl -s " + base + "/v1/models -H 'Authorization: Bearer <ACP_API_KEY>'",
            "curl -s " + base + "/v1/chat/completions \\",
            "  -H 'Authorization: Bearer <ACP_API_KEY>' -H 'Content-Type: application/json' \\",
            "  -d '{\"model\":\"gemini-4-carbon-low\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}'",
        ].join("\n");

        $("snippetAnthropic").textContent = [
            "export ANTHROPIC_BASE_URL='" + base + "'",
            "export ANTHROPIC_API_KEY='<ACP_API_KEY>'",
            "curl -s " + base + "/v1/messages \\",
            "  -H 'x-api-key: <ACP_API_KEY>' -H 'Content-Type: application/json' \\",
            "  -d '{\"model\":\"claude-sonnet-5-5-medium\",\"max_tokens\":256,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}'",
        ].join("\n");

        const gemEl = $("snippetGemini");
        if (gemEl) {
            gemEl.textContent = [
                "# New-API Gemini 渠道 Base URL: " + base + "  （支持 x-goog-api-key / ?key= / Bearer）",
                "curl -s '" + base + "/v1beta/models/gemini-4-carbon-low:generateContent' \\",
                "  -H 'x-goog-api-key: <ACP_API_KEY>' -H 'Content-Type: application/json' \\",
                "  -d '{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"hi\"}]}]}'",
                "# 流式 SSE: POST " + base + "/v1beta/models/gemini-4-carbon-low:streamGenerateContent?alt=sse",
            ].join("\n");
        }

        $("snippetAuthApi").textContent = [
            "# 1) 登录面板获取会话 Token",
            "TOKEN=$(curl -s " + base + "/auth/login -H 'Content-Type: application/json' -d '{\"password\":\"<PANEL_PWD>\"}' | jq -r .token)",
            "# 2) 发起隔离账号登录，获取 Google OAuth URL 与 flow_id",
            "curl -s " + base + "/auth/start -H \"Authorization: Bearer $TOKEN\" -H 'Content-Type: application/json' -d '{\"label\":\"acct01\"}'",
            "# 3) 提交回调 URL 或授权码完成登录",
            "curl -s " + base + "/auth/callback-url -H \"Authorization: Bearer $TOKEN\" -H 'Content-Type: application/json' -d '{\"flow_id\":\"<FLOW_ID>\",\"callback_url\":\"<URL_OR_CODE>\"}'",
        ].join("\n");
    }

    async function loadLogs() {
        const mySeq = ++state.logSeq;
        try {
            const level = $("logLevelSelect").value || "ALL";
            const data = await apiFetch("/panel/logs?level=" + encodeURIComponent(level) + "&limit=200");
            if (mySeq !== state.logSeq) return;
            const items = Array.isArray(data.items) ? data.items : [];
            const vp = $("logsViewport");
            vp.replaceChildren();
            if (items.length === 0) {
                const empty = document.createElement("div");
                empty.className = "empty-state";
                empty.textContent = "暂无符合条件的日志记录。";
                vp.appendChild(empty);
                return;
            }
            items.forEach((entry) => {
                const row = document.createElement("div");
                row.className = "log-row";
                const ts = document.createElement("span");
                ts.className = "log-ts";
                ts.textContent = entry.ts || "";
                const lvl = document.createElement("span");
                lvl.className = "log-lvl " + (entry.level || "INFO");
                lvl.textContent = entry.level || "INFO";
                const msg = document.createElement("span");
                msg.className = "log-msg";
                msg.textContent = "[" + (entry.logger || "agw_acp") + "] " + (entry.message || "");
                row.appendChild(ts);
                row.appendChild(lvl);
                row.appendChild(msg);
                vp.appendChild(row);
            });
            vp.scrollTop = vp.scrollHeight;
        } catch (err) {
            if (mySeq !== state.logSeq) return;
            showToast("加载日志失败: " + err.message, "error");
        }
    }

    // -----------------------------------------------------------------
    // Event Wiring
    // -----------------------------------------------------------------
    function bindEvents() {
        $("togglePwdBtn").addEventListener("click", () => {
            const input = $("loginPassword");
            input.type = input.type === "password" ? "text" : "password";
        });

        $("loginForm").addEventListener("submit", async (e) => {
            e.preventDefault();
            const errEl = $("loginError");
            errEl.classList.add("hidden");
            const btn = $("loginSubmitBtn");
            btn.disabled = true;
            try {
                const res = await apiFetch("/auth/login", {
                    method: "POST",
                    body: { password: $("loginPassword").value },
                });
                state.token = res.token || "";
                sessionStorage.setItem(TOKEN_KEY, state.token);
                $("loginPassword").value = "";
                showToast("登录成功", "success");
                showMainView();
            } catch (err) {
                errEl.textContent = err.message;
                errEl.classList.remove("hidden");
            } finally {
                btn.disabled = false;
            }
        });

        $("logoutBtn").addEventListener("click", async () => {
            try {
                await apiFetch("/auth/logout", { method: "POST" });
            } catch (_) {}
            state.token = "";
            sessionStorage.removeItem(TOKEN_KEY);
            showLoginView();
            showToast("已退出登录", "info");
        });

        document.querySelectorAll(".nav-tab").forEach((btn) => {
            btn.addEventListener("click", () => switchTab(btn.dataset.tab));
        });

        $("refreshAllBtn").addEventListener("click", refreshAll);
        $("startLoginBtn").addEventListener("click", handleStartLogin);
        $("submitCallbackBtn").addEventListener("click", handleSubmitCallback);
        $("pollCallbackBtn").addEventListener("click", handlePollCallback);
        $("cancelFlowBtn").addEventListener("click", handleCancelFlow);
        $("copyAuthUrlBtn").addEventListener("click", () => {
            const href = $("flowAuthUrlLink").getAttribute("href") || "";
            if (href && href !== "#") copyText(href, "登录链接");
        });

        // Accounts pool toolbar
        $("selectAllAccounts").addEventListener("change", () => {
            const visible = getFilteredAccounts().map((a) => a.account_id);
            if ($("selectAllAccounts").checked) visible.forEach((id) => state.selectedIds.add(id));
            else visible.forEach((id) => state.selectedIds.delete(id));
            renderAccountsList();
        });
        $("accountStatusFilter").addEventListener("change", renderAccountsList);
        $("refreshAllQuotasBtn").addEventListener("click", runBatchQuotaRefresh);
        $("batchEnableBtn").addEventListener("click", () => runBatchToggle(true));
        $("batchDisableBtn").addEventListener("click", () => runBatchToggle(false));
        $("batchDeleteBtn").addEventListener("click", runBatchDelete);
        $("goAddAccountBtn").addEventListener("click", () => {
            $("loginAccountId").value = "";
            $("loginLabel").value = "";
            $("loginProxyUrl").value = "";
            $("loginUseDefaultSlot").checked = false;
            switchTab("login");
        });
        $("refreshAccountsBtn").addEventListener("click", loadAccounts);

        // Stats tab controls
        $("refreshStatsBtn").addEventListener("click", loadStatsAll);
        $("recalcStatsCostsBtn").addEventListener("click", async () => {
            const btn = $("recalcStatsCostsBtn");
            btn.disabled = true;
            btn.textContent = "重算中...";
            try {
                const res = await apiFetch("/panel/stats/recalculate", { method: "POST" });
                await loadStatsAll();
                showToast(
                    "已按现行官方 API 单价重算：今日 " +
                        formatUsd(res.old_today_cost_usd, 4) +
                        " → " +
                        formatUsd(res.new_today_cost_usd, 4) +
                        "，累计 " +
                        formatUsd(res.old_total_cost_usd, 4) +
                        " → " +
                        formatUsd(res.new_total_cost_usd, 4),
                    "success"
                );
            } catch (err) {
                showToast("重算费用失败: " + err.message, "error");
            } finally {
                btn.disabled = false;
                btn.textContent = "按新价重算费用";
            }
        });
        $("statsAccountScope").addEventListener("change", loadAccountConsumption);
        $("statsAccountProtocol").addEventListener("change", loadAccountConsumption);
        $("resetAccountStatsBtn").addEventListener("click", async () => {
            const scope = $("statsAccountScope").value || "today";
            const protocol = $("statsAccountProtocol").value || "all";
            if (!window.confirm("确定要清零当前筛选视图的账号消耗统计吗？")) return;
            try {
                await apiFetch("/panel/stats/accounts/reset", {
                    method: "POST",
                    body: { scope, protocol },
                });
                showToast("已清零当前视图统计", "success");
                loadAccountConsumption();
            } catch (err) {
                showToast("清零失败: " + err.message, "error");
            }
        });

        // Overview, prompt protection & logs
        $("refreshOverviewBtn").addEventListener("click", () => {
            if (!state.promptSettingsBusy) {
                state.promptSettingsDirty = false;
            }
            if (!state.sessionSettingsBusy) {
                state.sessionSettingsDirty = false;
            }
            loadOverview();
        });
        if ($("saveSessionSettingsBtn")) $("saveSessionSettingsBtn").addEventListener("click", handleSaveSessionSettings);
        if ($("resetSessionSettingsBtn")) $("resetSessionSettingsBtn").addEventListener("click", handleResetSessionSettings);
        if ($("flushIdleSessionsBtn")) $("flushIdleSessionsBtn").addEventListener("click", handleFlushIdleSessions);
        [
            ["spPresetStandardBtn", "standard"],
            ["spPresetHybridBtn", "hybrid"],
            ["spPresetPinnedBtn", "pinned"],
        ].forEach(([id, preset]) => {
            const btn = $(id);
            if (btn) btn.addEventListener("click", () => handleSelectSessionPreset(preset));
        });
        SESSION_POLICY_INPUT_IDS.forEach((id) => {
            const el = $(id);
            if (!el) return;
            const markDirty = () => {
                state.sessionSettingsDirty = true;
            };
            el.addEventListener("change", markDirty);
            if (el.tagName === "INPUT" && el.type === "number") {
                el.addEventListener("input", markDirty);
            }
        });
        if ($("savePromptSettingsBtn")) $("savePromptSettingsBtn").addEventListener("click", handleSavePromptSettings);
        if ($("resetPromptSettingsBtn")) $("resetPromptSettingsBtn").addEventListener("click", handleResetPromptSettings);
        if ($("createApiTokenBtn")) $("createApiTokenBtn").addEventListener("click", handleCreateApiToken);
        PROMPT_SETTINGS_INPUT_IDS.forEach((id) => {
            const el = $(id);
            if (!el) return;
            const markDirty = () => {
                state.promptSettingsDirty = true;
            };
            el.addEventListener("change", markDirty);
            if (el.tagName === "INPUT" && el.type === "text" || el.tagName === "TEXTAREA") {
                el.addEventListener("input", markDirty);
            }
        });
        $("fetchModelsBtn").addEventListener("click", handleFetchModels);
        $("refreshLogsBtn").addEventListener("click", loadLogs);
        $("logLevelSelect").addEventListener("change", loadLogs);
        $("clearLogsBtn").addEventListener("click", async () => {
            try {
                await apiFetch("/panel/logs/clear", { method: "POST" });
                loadLogs();
                showToast("日志已清空", "info");
            } catch (err) {
                showToast("清空失败: " + err.message, "error");
            }
        });
        $("logAutoRefresh").addEventListener("change", () => {
            if (state.logPollTimer) {
                clearInterval(state.logPollTimer);
                state.logPollTimer = null;
            }
            if ($("logAutoRefresh").checked) {
                state.logPollTimer = setInterval(() => {
                    if (state.activeTab === "logs") loadLogs();
                }, 4000);
            }
        });

        document.querySelectorAll("[data-copy-target]").forEach((btn) => {
            btn.addEventListener("click", () => {
                const el = $(btn.dataset.copyTarget);
                if (el) copyText(el.textContent || "", "命令示例");
            });
        });

        $("closeEditModalBtn").addEventListener("click", closeEditModal);
        $("cancelEditBtn").addEventListener("click", closeEditModal);
        $("saveEditBtn").addEventListener("click", handleSaveEdit);
        $("editModal").addEventListener("click", (e) => {
            if (e.target === $("editModal")) closeEditModal();
        });

        $("closeTestMsgModalBtn").addEventListener("click", closeTestMsgModal);
        $("cancelTestMsgBtn").addEventListener("click", closeTestMsgModal);
        $("sendTestMsgBtn").addEventListener("click", handleRunTestMessage);
        $("copyTestMsgReplyBtn").addEventListener("click", () => {
            copyText($("testMsgReplyText").textContent || "", "测试回复");
        });
        $("testMsgModal").addEventListener("click", (e) => {
            if (e.target === $("testMsgModal")) closeTestMsgModal();
        });
        document.querySelectorAll("[data-test-preset]").forEach((btn) => {
            btn.addEventListener("click", () => {
                $("testMsgPromptInput").value = btn.dataset.testPreset || "请只回复 OK";
            });
        });
        $("testMsgPromptInput").addEventListener("keydown", (e) => {
            if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
                e.preventDefault();
                if ($("sendTestMsgBtn").disabled) return;
                handleRunTestMessage();
            }
        });
    }

    initTheme();
    bindEvents();
    checkSession();
})();
