#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# SPDX-License-Identifier: GPL-3.0
#
# GNU Radio Python Flow Graph
# Title: Not titled yet
# Author: root
# GNU Radio version: 3.10.10.0

import os
import sys
import time
import signal
from argparse import ArgumentParser

sys.path.append(os.environ.get('GRC_HIER_PATH', os.path.expanduser('~/.grc_gnuradio')))

from gnuradio import blocks
from gnuradio import gr
from gnuradio import ofdm_ch_est
from gnuradio import ofdm_demod
from gnuradio import ofdm_detect
from gnuradio import ofdm_sync
from gnuradio import burst_capture
from gnuradio import uhd
from new_hier_lsig_dec import new_hier_lsig_dec


class ofdm_MIMO(gr.top_block):

    def __init__(self, MIMO_size=2, run=0, nsym=87):
        gr.top_block.__init__(self, "Not titled yet", catch_exceptions=True)

        ##################################################
        # Variables
        ##################################################
        self.samp_rate  = samp_rate  = 5e6
        self.len_file   = len_file   = 100000
        self.ctr_freq   = ctr_freq   = 5.0e9
        self.MIMO_size  = MIMO_size  = int(MIMO_size)

        ant_cfg = 0

        rx_addrs_all = [
            "addr=10.10.24.18",
            "addr=10.10.24.17",
#           "addr=10.10.24.16",
            "addr=10.10.24.15",
            "addr=10.10.24.14",
            "addr=10.10.24.11",
        ]
        num_devs = (MIMO_size + 1) // 2
        if num_devs > len(rx_addrs_all):
            raise ValueError(f"Need {num_devs} devices but only have {len(rx_addrs_all)} IPs")
        rx_addrs = rx_addrs_all[:num_devs]

        base_out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data/GRAW/USRP_output")
        os.makedirs(base_out_dir, exist_ok=True)

        if run is None:
            existing = [d for d in os.listdir(base_out_dir)
                        if d.startswith(f"wlan_ch_est_MIMO{MIMO_size}")]
            run_idx  = len(existing)
        else:
            run_idx = run
        ts       = time.strftime("%Y%m%d_%H%M%S")
        exp_prefix = f"wlan_ch_est_MIMO{MIMO_size}_run{run_idx:03d}_{ts}"
        out_dir    = os.path.join(base_out_dir, exp_prefix)
        os.makedirs(out_dir, exist_ok=True)

        ##################################################
        # Block lists
        ##################################################
        self.usrp       = []
        self.head       = []
        self.det        = []
        self.sync       = []
        self.chest      = []
        self.demod      = []
        self.lsig       = []
        self.delay0     = []
        self.delay1     = []
        self.iqD        = []
        self.bc         = []
        self.sinks      = []
        self.null_sinks = []
        self.payload_delay = []
        self.payload_bc    = []

        D_total = 479
        # Payload capture parameters
        # Trigger aligns with LTF start (sample 160); payload at sample 2400
        payload_trigger_offset = 2400 - 160  # = 2240 samples after trigger
        payload_len = nsym * 80

        ##################################################
        # USRP sources
        ##################################################
        for dev_i, addr in enumerate(rx_addrs):
            ch_list = [0] if (dev_i == num_devs - 1 and MIMO_size % 2 == 1) else [0, 1]
            u = uhd.usrp_source(
                ",".join((addr, "")),
                uhd.stream_args(cpu_format="fc32", args="", channels=ch_list),
            )
            u.set_samp_rate(samp_rate)
            for ch in ch_list:
                u.set_center_freq(ctr_freq, ch)
                u.set_antenna("RX2" if ch == 0 else "TX/RX", ch)
                u.set_normalized_gain(0.8, ch)
            self.usrp.append(u)

        for u in self.usrp:
            u.set_clock_source("external")
            u.set_time_source("external")
        time.sleep(1.0)

        for u in self.usrp:
            u.set_time_next_pps(uhd.time_spec_t(0.0))
        time.sleep(2.0)

        future = self.usrp[0].get_time_now().get_real_secs() + 2.0
        ts_uhd = uhd.time_spec_t(future)
        for u in self.usrp:
            u.set_start_time(ts_uhd)

        ##################################################
        # Per-RX chain
        ##################################################
        stream_map = []
        for i in range(MIMO_size):
            stream_map.append((i, self.usrp[i // 2], i % 2))

        for i, u, ch in stream_map:
            rx_prefix = f"RX_{i}"

            h  = blocks.head(gr.sizeof_gr_complex, int(500.0 * len_file))
            d  = ofdm_detect.my_ofdm_detect(16, 0.55, 70, 100)
            s  = ofdm_sync.my_ofdm_sync(True)
            ce = ofdm_ch_est.ofdm_ch_est(
                64, 32, 8,
                [6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,
                 28,29,30,31,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,
                 50,51,52,53,54,55,56,57,58],
                [1+0j,1+0j,-1+0j,-1+0j,1+0j,1+0j,-1+0j,1+0j,-1+0j,1+0j,1+0j,
                 1+0j,1+0j,1+0j,1+0j,-1+0j,-1+0j,1+0j,1+0j,-1+0j,1+0j,-1+0j,
                 1+0j,1+0j,1+0j,1+0j,1+0j,-1+0j,-1+0j,1+0j,1+0j,-1+0j,1+0j,
                 -1+0j,1+0j,-1+0j,-1+0j,-1+0j,-1+0j,-1+0j,1+0j,1+0j,-1+0j,
                 -1+0j,1+0j,-1+0j,1+0j,-1+0j,1+0j,1+0j,1+0j,1+0j],
                2, False,
                f"{out_dir}/{rx_prefix}_ce_sync_idx.bin",
                True,
                i)
            dm = ofdm_demod.my_ofdm_demod(
                64, 16, 4,
                [6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,
                 28,29,30,31,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,
                 50,51,52,53,54,55,56,57,58],
                [5, 19, 32, 46],
                0.1, 1)
            ls = new_hier_lsig_dec()

            iqD  = blocks.delay(gr.sizeof_gr_complex, D_total)
            del0 = blocks.delay(gr.sizeof_char, 24)
            del1 = blocks.delay(gr.sizeof_char, (-24 + 160 + 12 - 16))
            bc   = burst_capture.burst_capture(
                240, 0, False,
                f"{out_dir}/{rx_prefix}_sync_idx.bin",
                True)

            ce_sink    = blocks.file_sink(gr.sizeof_gr_complex * 52,
                                          f"{out_dir}/{rx_prefix}_ch_est.iq", False)
            lsig_sink  = blocks.file_sink(gr.sizeof_char,
                                          f"{out_dir}/{rx_prefix}_lsig_bit.bin", False)
            burst_sink = blocks.file_sink(gr.sizeof_gr_complex,
                                          f"{out_dir}/{rx_prefix}_preamble.iq", False)

            # Payload capture: delay trigger to align with payload start
            p_del  = blocks.delay(gr.sizeof_char, payload_trigger_offset)
            p_bc   = burst_capture.burst_capture(
                payload_len, 0, False,
                f"{out_dir}/{rx_prefix}_payload_sync_idx.bin",
                True)
            p_sink = blocks.file_sink(gr.sizeof_gr_complex,
                                       f"{out_dir}/{rx_prefix}_payload.iq", False)

            null_det  = blocks.null_sink(gr.sizeof_float)
            null_sync = blocks.null_sink(gr.sizeof_float)

            self.head.append(h)
            self.det.append(d)
            self.sync.append(s)
            self.chest.append(ce)
            self.demod.append(dm)
            self.lsig.append(ls)
            self.delay0.append(del0)
            self.delay1.append(del1)
            self.iqD.append(iqD)
            self.bc.append(bc)
            self.payload_delay.append(p_del)
            self.payload_bc.append(p_bc)
            self.null_sinks += [null_det, null_sync]
            self.sinks      += [ce_sink, lsig_sink, burst_sink, p_sink]

            ##################################################
            # Connections
            ##################################################
            self.connect((u, ch),  (h, 0))
            self.connect((h, 0),   (d, 0))
            self.connect((d, 0),   (s, 1))
            self.connect((d, 1),   (null_det, 0))
            self.connect((h, 0),   (s, 0))
            self.connect((s, 1),   (null_sync, 0))

            self.connect((s, 0),   (del0, 0))
            self.connect((del0, 0),(ce, 1))
            self.connect((del0, 0),(del1, 0))

            self.connect((h, 0),   (iqD, 0))
            self.connect((iqD, 0), (ce, 0))
            self.connect((iqD, 0), (dm, 0))
            self.connect((del1, 0),(dm, 1))
            self.connect((ce, 0),  (dm, 2))

            self.connect((ce, 0),  (ce_sink, 0))
            self.connect((dm, 0),  (ls, 0))
            self.connect((ls, 0),  (lsig_sink, 0))

            self.connect((iqD, 0), (bc, 0))
            self.connect((s, 0),   (bc, 1))
            self.connect((bc, 0),  (burst_sink, 0))

            # Payload capture connections
            self.connect((s, 0),    (p_del, 0))
            self.connect((p_del, 0),(p_bc, 1))
            self.connect((iqD, 0),  (p_bc, 0))
            self.connect((p_bc, 0), (p_sink, 0))

    ##################################################
    # Getters / Setters
    ##################################################
    def get_samp_rate(self):
        return self.samp_rate

    def set_samp_rate(self, samp_rate):
        self.samp_rate = samp_rate
        for u in self.usrp:
            u.set_samp_rate(samp_rate)

    def get_len_file(self):
        return self.len_file

    def set_len_file(self, len_file):
        self.len_file = len_file
        for h in self.head:
            h.set_length(int(5.0 * self.len_file))

    def get_ctr_freq(self):
        return self.ctr_freq

    def set_ctr_freq(self, ctr_freq):
        self.ctr_freq = ctr_freq
        for u in self.usrp:
            u.set_center_freq(self.ctr_freq, 0)
            try:
                u.set_center_freq(self.ctr_freq, 1)
            except RuntimeError:
                pass

    def get_MIMO_size(self):
        return self.MIMO_size

    def set_MIMO_size(self, MIMO_size):
        self.MIMO_size = MIMO_size


def main(top_block_cls=ofdm_MIMO, options=None):
    parser = ArgumentParser()
    parser.add_argument("--mimo", type=int, default=2,
                        help="MIMO size (number of RX streams)")
    parser.add_argument("--run", type=int, default=None,
                        help="Run index (auto-increment if omitted)")
    parser.add_argument("--nsym", type=int, default=87,
                        help="Number of payload OFDM symbols (87 for PSDULen=256, 23 for PSDULen=64)")
    args = parser.parse_args()

    tb = top_block_cls(MIMO_size=args.mimo, run=args.run, nsym=args.nsym)

    def sig_handler(sig=None, frame=None):
        tb.stop()
        tb.wait()
        sys.exit(0)

    signal.signal(signal.SIGINT,  sig_handler)
    signal.signal(signal.SIGTERM, sig_handler)

    tb.start()
    try:
        input('Press Enter to quit: ')
    except EOFError:
        pass
    tb.stop()
    tb.wait()


if __name__ == '__main__':
    main()
