"""Nhãn Position Forest phải TRÙNG mã gốc trên toàn bộ caption CROHME, cả hai chiều."""
from __future__ import annotations

import torch

from posformer_v2.dataio import build_batches, build_pf_targets, to_bi_tgt_out
from posformer_v2.dataio.pos_forest import out2layernum_and_pos, tgt2muti_label


def test_token_ids_match_official_hardcoded(vocab):
    # mã gốc dùng id cứng trong label_make_muti.py và arm.py
    assert len(vocab) == 113
    assert [vocab.id(t) for t in ["{", "}", "^", "_", "\\frac", "\\sqrt", "[", "]"]] == [110, 112, 82, 83, 53, 74, 42, 81]


def test_simple_example(vocab, pf):
    toks = "x ^ { a ^ { b } } + \\frac { 1 } { y _ { 2 } }".split()
    p = pf.paths(vocab.encode(toks))
    assert p[0] == [3]            # x
    assert p[3] == [4, 3]         # a (mũ)
    assert p[6] == [4, 4, 3]      # b (mũ của mũ)
    assert p[12] == [4, 3]        # 1 (tử)
    assert p[15] == [5, 3]        # y (mẫu)
    assert p[18] == [5, 5, 3]     # 2 (chỉ số dưới trong mẫu)


def test_all_captions_both_directions(official, vocab, pf, crohme_captions):
    n = 0
    for split, caps in crohme_captions.items():
        for name, toks in caps:
            ids = vocab.encode(toks)
            for tgt in ([vocab.SOS_IDX] + ids, [vocab.EOS_IDX] + ids[::-1]):
                ours = pf.indices2muti_label(tgt)
                theirs = official.lmm.indices2muti_label(list(tgt))
                assert ours == theirs, (split, name)
                n += 1
    assert n == 2 * sum(len(c) for c in crohme_captions.values())


def test_batch_targets_match_official(official, vocab, pf, crohme_captions):
    """Ghép batch như lúc train: tgt/out hai chiều + đầu vào PosDecoder + nhãn độ sâu/vị trí."""
    caps = crohme_captions["train"]
    ids = [vocab.encode(t) for _, t in caps]
    # gom batch theo độ dài (đủ các trường hợp hàng dài nhất / có pad)
    batches, _ = build_batches([len(x) for x in ids], [len(x) for x in ids], 8, 10**9, 10**9, 200)
    for bt in batches:
        idx = [ids[k] for k in bt]
        tgt, out = to_bi_tgt_out(idx)
        o_tgt, o_out = official.ut.to_bi_tgt_out(idx, torch.device("cpu"))
        assert torch.equal(tgt, o_tgt) and torch.equal(out, o_out)
        pf_in, layer_t, pos_t = build_pf_targets([pf.paths(x) for x in idx], tgt.size(1))
        o_pf_in = torch.FloatTensor(official.lmm.tgt2muti_label(tgt.tolist()))
        o_layer, o_pos = official.lmm.out2layernum_and_pos(tgt.tolist())
        assert torch.equal(pf_in, o_pf_in)
        assert torch.equal(layer_t, torch.LongTensor(o_layer))
        assert torch.equal(pos_t, torch.LongTensor(o_pos))
        # bản chép hàm mức-batch cũng phải trùng
        assert tgt2muti_label(pf, tgt.tolist()) == official.lmm.tgt2muti_label(tgt.tolist())
        assert out2layernum_and_pos(pf, tgt.tolist()) == (o_layer, o_pos)
