"""Loopback-only async Streamable-HTTP Virtual MCP server with Suspended-Future tool bridging."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import math
import os
import secrets
import socket
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import uvicorn
from starlette.applications import Starlette
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from .translators import (
    ToolCallRecord,
    ToolDef,
    ToolNameMapper,
    compact_schema_for_mcp,
    compact_tool_description_for_mcp,
)

log = logging.getLogger("agw_acp.virtual_mcp")

_MAX_MCP_BODY_BYTES = 16 * 1024 * 1024  # 16 MB hard cap on local MCP payloads


class ToolCallCancelledError(Exception):
    """Dedicated exception for cancelling a suspended virtual MCP tool call without overloading CancelledError."""


@dataclass(frozen=True)
class ToolCallResolution:
    """Result supplied by the external API caller to resume a suspended MCP tool call."""

    content: str
    is_error: bool = False


@dataclass
class PendingToolCall:
    """Represents a suspended `tools/call` HTTP POST awaiting client `tool_result`."""

    record: ToolCallRecord
    future: asyncio.Future[ToolCallResolution]
    request_id: Any


@dataclass
class RegisteredMcpRoute:
    """Per-session virtual MCP route state."""

    route_token: str
    tools: List[ToolDef]
    mapper: ToolNameMapper
    safety_timeout: float
    on_tool_call: Callable[[PendingToolCall], None]
    pending_by_call_id: Dict[str, PendingToolCall] = field(default_factory=dict)
    pending_by_rpc_id: Dict[Any, PendingToolCall] = field(default_factory=dict)
    closed: bool = False

    def cancel_all(self, reason: str = "Session closed or cancelled") -> None:
        self.closed = True
        for pending in list(self.pending_by_call_id.values()):
            if not pending.future.done():
                pending.future.set_exception(ToolCallCancelledError(reason))
        self.pending_by_call_id.clear()
        self.pending_by_rpc_id.clear()


class VirtualMCPServer:
    """In-process 127.0.0.1 Streamable-HTTP MCP server multiplexing per-session dynamic tools.

    Design invariant:
    - Bound strictly to `127.0.0.1` on an ephemeral OS-assigned port (exclusive bind on Windows).
    - Each ACP session gets an unguessable 24-byte URL-safe path secret `/mcp/{route_token}`
      verified with constant-time `hmac.compare_digest`.
    - When `agy acp` invokes `tools/call`, the HTTP handler suspends on an `asyncio.Future`
      while notifying SessionManager; SessionManager's watchdog owns the exact per-dispatch
      `tool_wait_timeout`, so late-coalesced parallel calls never prematurely time out before
      being dispatched to the client.
    """

    def __init__(self, *, server_name: str = "vt"):
        self.server_name = server_name
        self._routes: Dict[str, RegisteredMcpRoute] = {}
        self._sock: Optional[socket.socket] = None
        self._server: Optional[uvicorn.Server] = None
        self._serve_task: Optional[asyncio.Task[None]] = None
        self._port: int = 0

    @property
    def port(self) -> int:
        return self._port

    async def start(self) -> None:
        if self._server is not None:
            return
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if os.name == "nt":
            # Prevent port co-binding/hijacking by other local processes on Windows.
            exclusive = getattr(socket, "SO_EXCLUSIVEADDRUSE", None)
            if exclusive is not None:
                sock.setsockopt(socket.SOL_SOCKET, exclusive, 1)
        else:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        sock.listen(1024)
        sock.setblocking(False)
        self._sock = sock
        self._port = int(sock.getsockname()[1])

        app = Starlette(
            routes=[
                Route("/mcp/{route_token}", self._handle_mcp_post, methods=["POST"]),
            ]
        )
        uv_cfg = uvicorn.Config(
            app=app,
            host="127.0.0.1",
            port=self._port,
            log_level="warning",
            access_log=False,
            lifespan="off",
        )
        server = uvicorn.Server(uv_cfg)
        server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
        self._server = server
        self._serve_task = asyncio.create_task(server.serve(sockets=[sock]), name="virtual-mcp-server")

        for _ in range(200):
            if server.started:
                log.info("VirtualMCPServer listening on http://127.0.0.1:%d", self._port)
                return
            if self._serve_task.done():
                exc = self._serve_task.exception() if not self._serve_task.cancelled() else "cancelled"
                await self.stop()
                raise RuntimeError(f"VirtualMCPServer failed to start: {exc}")
            await asyncio.sleep(0.01)

        await self.stop()
        raise RuntimeError("VirtualMCPServer timed out waiting to start")

    async def stop(self) -> None:
        for route in list(self._routes.values()):
            route.cancel_all("VirtualMCPServer shutting down")
        self._routes.clear()

        if self._server is not None:
            self._server.should_exit = True
        if self._serve_task is not None:
            try:
                await asyncio.wait_for(self._serve_task, timeout=3.0)
            except asyncio.TimeoutError:
                self._serve_task.cancel()
                try:
                    await self._serve_task
                except (asyncio.CancelledError, Exception):
                    pass
            except (asyncio.CancelledError, Exception):
                pass
            self._serve_task = None
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None
        self._server = None
        self._port = 0

    def active_route_count(self) -> int:
        return len(self._routes)

    def register_session(
        self,
        tools: Sequence[ToolDef],
        mapper: ToolNameMapper,
        *,
        safety_timeout: float,
        on_tool_call: Callable[[PendingToolCall], None],
    ) -> RegisteredMcpRoute:
        if self._port <= 0:
            raise RuntimeError("VirtualMCPServer has not been started")
        if len(self._routes) >= 4096:
            raise RuntimeError("VirtualMCPServer active route limit (4096) exceeded")
        token = secrets.token_urlsafe(24)
        route = RegisteredMcpRoute(
            route_token=token,
            tools=list(tools),
            mapper=mapper,
            safety_timeout=max(safety_timeout, 60.0),
            on_tool_call=on_tool_call,
        )
        self._routes[token] = route
        return route

    def unregister_session(self, route_token: str) -> None:
        route = self._routes.pop(route_token, None)
        if route is not None:
            route.cancel_all("Session unregistered")

    def build_acp_mcp_config(self, route_token: str) -> List[Dict[str, Any]]:
        return [
            {
                "type": "http",
                "name": self.server_name,
                "url": f"http://127.0.0.1:{self._port}/mcp/{route_token}",
                "headers": [],
            }
        ]

    async def _read_bounded_json(self, request: Request) -> tuple[Optional[Dict[str, Any]], Optional[JSONResponse]]:
        chunks: List[bytes] = []
        total = 0
        try:
            async with asyncio.timeout(30.0):
                async for chunk in request.stream():
                    total += len(chunk)
                    if total > _MAX_MCP_BODY_BYTES:
                        return None, JSONResponse(
                            {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Request too large"}},
                            status_code=413,
                        )
                    chunks.append(chunk)
        except TimeoutError:
            return None, JSONResponse(
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32000, "message": "Request body read timed out"}},
                status_code=408,
            )
        except ClientDisconnect:
            return None, JSONResponse(
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Client disconnected"}},
                status_code=400,
            )
        def _reject_non_finite(token: str) -> Any:
            raise ValueError(f"Non-standard JSON constant: {token}")

        try:
            body = json.loads(b"".join(chunks).decode("utf-8"), parse_constant=_reject_non_finite)
        except Exception:
            return None, JSONResponse(
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}},
                status_code=400,
            )
        if not isinstance(body, dict):
            return None, JSONResponse(
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}},
                status_code=400,
            )
        return body, None

    async def _handle_mcp_post(self, request: Request) -> Response:
        route_token = request.path_params.get("route_token", "")
        route = self._routes.get(route_token)
        if route is None or not hmac.compare_digest(route.route_token, route_token):
            return JSONResponse(
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32004, "message": "Unknown MCP session"}},
                status_code=404,
            )

        body, err_resp = await self._read_bounded_json(request)
        if err_resp is not None or body is None:
            return err_resp  # type: ignore[return-value]

        # Re-check route liveness after awaiting body stream (guards unregister_session race, P0-2).
        if route.closed or self._routes.get(route_token) is not route:
            return JSONResponse(
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32004, "message": "Unknown MCP session"}},
                status_code=404,
            )

        method = body.get("method")
        raw_req_id = body.get("id")
        # JSON-RPC 2.0 strictly allows id to be string | finite number (non-bool) | null.
        is_valid_id = (
            raw_req_id is None
            or isinstance(raw_req_id, str)
            or (isinstance(raw_req_id, int) and not isinstance(raw_req_id, bool))
            or (isinstance(raw_req_id, float) and math.isfinite(raw_req_id))
        )
        safe_req_id = raw_req_id if is_valid_id else None
        hashable_req_id = (
            safe_req_id if isinstance(safe_req_id, (int, str)) and not isinstance(safe_req_id, bool) else None
        )
        params = body.get("params") if isinstance(body.get("params"), dict) else {}

        if method in ("notifications/initialized", "notifications/roots/list_changed"):
            return Response(status_code=202)

        if method == "notifications/cancelled":
            cancelled_id = params.get("requestId")
            if isinstance(cancelled_id, (int, str)) and not isinstance(cancelled_id, bool):
                pending = route.pending_by_rpc_id.pop(cancelled_id, None)
                if pending is not None:
                    route.pending_by_call_id.pop(pending.record.call_id, None)
                    if not pending.future.done():
                        pending.future.set_exception(ToolCallCancelledError("ACP cancelled tool call"))
            return Response(status_code=202)

        if method == "initialize":
            return JSONResponse(
                {
                    "jsonrpc": "2.0",
                    "id": safe_req_id,
                    "result": {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "agw-acp-virtual-mcp", "version": "0.1.0"},
                    },
                }
            )

        if method == "tools/list":
            mcp_tools = [
                {
                    "name": t.mcp_name,
                    "description": compact_tool_description_for_mcp(t),
                    "inputSchema": compact_schema_for_mcp(t.input_schema, tool_name=t.original_name),
                }
                for t in route.tools
            ]
            return JSONResponse({"jsonrpc": "2.0", "id": safe_req_id, "result": {"tools": mcp_tools}})

        if method == "tools/call":
            raw_name_val = params.get("name")
            raw_name = raw_name_val.strip() if isinstance(raw_name_val, str) else ""
            known_names = {t.mcp_name for t in route.tools} | {t.original_name for t in route.tools} | {
                f"mcp_{self.server_name}_{t.mcp_name}" for t in route.tools
            }
            if not raw_name or raw_name not in known_names:
                return JSONResponse(
                    {
                        "jsonrpc": "2.0",
                        "id": safe_req_id,
                        "error": {"code": -32602, "message": f"Unknown tool: {raw_name}"},
                    }
                )
            if route.closed or self._routes.get(route_token) is not route:
                return JSONResponse(
                    {"jsonrpc": "2.0", "id": safe_req_id, "error": {"code": -32004, "message": "Unknown MCP session"}},
                    status_code=404,
                )

            raw_args = params.get("arguments")
            arguments = raw_args if isinstance(raw_args, dict) else {}
            original_name = route.mapper.to_original(raw_name)
            call_id = f"call_{secrets.token_hex(12)}"

            loop = asyncio.get_running_loop()
            fut: asyncio.Future[ToolCallResolution] = loop.create_future()
            pending = PendingToolCall(
                record=ToolCallRecord(call_id=call_id, name=original_name, arguments=arguments),
                future=fut,
                request_id=hashable_req_id,
            )
            route.pending_by_call_id[call_id] = pending
            if hashable_req_id is not None:
                route.pending_by_rpc_id[hashable_req_id] = pending

            try:
                route.on_tool_call(pending)
            except Exception as exc:
                route.pending_by_call_id.pop(call_id, None)
                if hashable_req_id is not None:
                    route.pending_by_rpc_id.pop(hashable_req_id, None)
                return JSONResponse(
                    {
                        "jsonrpc": "2.0",
                        "id": safe_req_id,
                        "result": {
                            "isError": True,
                            "content": [{"type": "text", "text": f"Gateway tool dispatch error: {exc}"}],
                        },
                    }
                )

            try:
                resolution = await asyncio.wait_for(fut, timeout=route.safety_timeout)
                mcp_result: Dict[str, Any] = {
                    "content": [{"type": "text", "text": resolution.content}],
                }
                if resolution.is_error:
                    mcp_result["isError"] = True
                return JSONResponse({"jsonrpc": "2.0", "id": safe_req_id, "result": mcp_result})
            except asyncio.TimeoutError:
                return JSONResponse(
                    {
                        "jsonrpc": "2.0",
                        "id": safe_req_id,
                        "error": {"code": -32800, "message": "Tool call timed out waiting for client result"},
                    }
                )
            except ToolCallCancelledError:
                return JSONResponse(
                    {
                        "jsonrpc": "2.0",
                        "id": safe_req_id,
                        "error": {"code": -32800, "message": "Tool call cancelled"},
                    }
                )
            finally:
                route.pending_by_call_id.pop(call_id, None)
                if hashable_req_id is not None and route.pending_by_rpc_id.get(hashable_req_id) is pending:
                    route.pending_by_rpc_id.pop(hashable_req_id, None)

        return JSONResponse(
            {
                "jsonrpc": "2.0",
                "id": safe_req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        )
