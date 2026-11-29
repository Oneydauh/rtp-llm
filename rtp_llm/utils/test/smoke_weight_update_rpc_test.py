import unittest

import grpc

from rtp_llm.RL.rl_inference_client import AsyncRpcInferenceClient
from rtp_llm.config.server_config import ServerConfig
from rtp_llm.cpp.model_rpc.proto import model_rpc_service_pb2 as pb
from rtp_llm.cpp.model_rpc.proto import model_rpc_service_pb2_grpc as rpc
from rtp_llm.utils.test.smoke_weight_update_rpc import (
    paused_weight_update,
    rank_addresses,
)


class Rank(rpc.RpcServiceServicer):
    def __init__(self, state, rank, fail):
        self.state, self.rank, self.fail = state, rank, fail

    async def call(self, phase, request, ctx):
        self.state[self.rank].append(phase)
        if self.rank == 1 and phase == "update" and self.fail == "lost_reply":
            await ctx.abort(grpc.StatusCode.UNAVAILABLE, "reply lost after commit")
        if self.rank == 1 and phase == "update" and self.fail == "busy_once" and self.state[1].count(phase) == 1:
            await ctx.abort(grpc.StatusCode.ABORTED, "Weight update busy; retry after every rank is idle")
        if self.rank == 1 and phase == self.fail:
            await ctx.abort(grpc.StatusCode.FAILED_PRECONDITION, phase)
        if phase == "update" and (
            not all("pause" in calls for calls in self.state)
            or (request.name, request.desc, request.method)
            != ("norm", "abcd", "cuda_ipc")
        ):
            await ctx.abort(
                grpc.StatusCode.FAILED_PRECONDITION, "incomplete pause/update"
            )
        if phase == "restart" and not all("update" in calls for calls in self.state):
            await ctx.abort(grpc.StatusCode.FAILED_PRECONDITION, "incomplete update")
        return pb.EmptyPB()

    async def SetPause(self, request, context):
        return await self.call("pause", request, context)

    async def UpdateWeights(self, request, context):
        return await self.call("update", request, context)

    async def SetRestart(self, request, context):
        return await self.call("restart", request, context)


class UpdateBarrierTest(unittest.IsolatedAsyncioTestCase):
    async def test_partial_update_fences_restart_and_retries_only_the_rejected_rank(self):
        calls = [[], []]
        servers, members, ranks = [], [], []
        try:
            for rank in range(2):
                server = grpc.aio.server()
                ranks.append(Rank(calls, rank, "update"))
                rpc.add_RpcServiceServicer_to_server(ranks[-1], server)
                port = server.add_insecure_port("127.0.0.1:0")
                await server.start()
                servers.append(server)
                members.append(f"127.0.0.1:{port}")
            client = AsyncRpcInferenceClient(members)
            await client.pause_servers()
            request = ("norm", "abcd", "cuda_ipc")
            self.assertEqual(await client.update_weights(*request), dict(zip(members, (True, False))))
            for address in (None, members[0]):
                with self.assertRaisesRegex(RuntimeError, "Cannot restart"):
                    await client.restart_servers(address)
            with self.assertRaisesRegex(RuntimeError, "Previous weight update"):
                await client.update_weights("other", "abcd", "cuda_ipc")
            ranks[1].fail = None
            self.assertTrue(all((await client.update_weights(*request)).values()))
            self.assertTrue(all((await client.restart_servers()).values()))
            self.assertEqual(calls, [["pause", "update", "restart"], ["pause", "update", "update", "restart"]])
            # A lost reply is not proof of rejection. No retry, no restart.
            await client.pause_servers()
            ranks[1].fail = "lost_reply"
            self.assertFalse(all((await client.update_weights(*request)).values()))
            calls_at_failure = [list(history) for history in calls]
            self.assertFalse(all((await client.update_weights(*request)).values()))
            with self.assertRaisesRegex(RuntimeError, "Cannot restart"):
                await client.restart_servers()
            self.assertEqual(calls, calls_at_failure)
        finally:
            for server in servers:
                await server.stop(0)

    def test_server_port_layout(self):
        config = ServerConfig()
        config.worker_info_port_num = 13
        self.assertEqual(
            rank_addresses(16000, config, 2),
            ["127.0.0.1:16001", "127.0.0.1:16014"],
        )

    async def test_all_ranks_and_failure_barriers(self):
        for failure, phases in (
            (None, ["pause", "update", "restart"]),
            ("busy_once", ["pause", "update", "restart"]),
            ("pause", ["pause"]),
            ("update", ["pause", "update"]),
            ("restart", ["pause", "update", "restart"]),
        ):
            with self.subTest(failure=failure):
                state = [[], []]
                servers, members = [], []
                try:
                    for rank in range(2):
                        server = grpc.aio.server()
                        rpc.add_RpcServiceServicer_to_server(
                            Rank(state, rank, failure), server
                        )
                        port = server.add_insecure_port("127.0.0.1:0")
                        await server.start()
                        servers.append(server)
                        members.append(f"127.0.0.1:{port}")
                    op = paused_weight_update(members, "norm", "abcd", 10)
                    if failure is None or failure == "busy_once":
                        await op
                    else:
                        with self.assertRaisesRegex(RuntimeError, failure):
                            await op
                    self.assertEqual(state, [phases, ["pause", "update", "update", "restart"] if failure == "busy_once" else phases])
                finally:
                    for server in servers:
                        await server.stop(0)


if __name__ == "__main__":
    unittest.main()
