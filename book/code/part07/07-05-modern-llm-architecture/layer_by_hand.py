"""7.5장 §1: SmolLM2-135M의 layer를 직접 짠 RMSNorm·RoPE·GQA·SwiGLU로 다시 계산한다.

transformers의 모듈은 weight를 꺼내는 데만 쓰고, 계산은 아래 함수들이 torch 연산으로 한다.
1. layer 0: 모델이 낸 hidden_states[0](embedding)을 넣어 hidden_states[1]과 비교한다.
2. layer 30개 + 마지막 RMSNorm + LM head를 모두 손으로 돌려 모델의 logits와 비교한다.
3. 참고로 같은 모델을 attention 구현 eager로 읽어 sdpa와의 차이를 같은 자리에서 잰다.
입력은 코드 안의 영어 문장 하나다. 무작위가 없어 seed가 없다.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
TEXT = "Modern language models change a few parts of the original Transformer block."


def rms_norm(x, w, eps):                      # §2: 평균을 빼지 않고 RMS로만 나눈다
    return w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))


def rope_cos_sin(T, d_h, base):               # §4: 위치 m, 차원 쌍 i의 각도 m·θ_i
    inv_freq = 1.0 / base ** (torch.arange(0, d_h, 2, dtype=torch.float32) / d_h)
    ang = torch.arange(T, dtype=torch.float32)[:, None] * inv_freq        # (T, d_h/2)
    ang = torch.cat([ang, ang], dim=-1)                                   # rotate_half 꼴: i와 i + d_h/2가 쌍
    return ang.cos(), ang.sin()


def rope(x, cos, sin):                        # x (B, heads, T, d_h)
    half = x.shape[-1] // 2
    rot = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos + rot * sin


def attention(x, a, h, h_kv, cos, sin):       # §5: key·value head h_kv개를 query head h개가 나눠 쓴다
    B, T, D = x.shape
    d_h = D // h
    q = (x @ a.q_proj.weight.T).view(B, T, h, d_h).transpose(1, 2)        # (B, h, T, d_h)
    k = (x @ a.k_proj.weight.T).view(B, T, h_kv, d_h).transpose(1, 2)     # (B, h_kv, T, d_h)
    v = (x @ a.v_proj.weight.T).view(B, T, h_kv, d_h).transpose(1, 2)
    q, k = rope(q, cos, sin), rope(k, cos, sin)
    k, v = k.repeat_interleave(h // h_kv, dim=1), v.repeat_interleave(h // h_kv, dim=1)
    s = q @ k.transpose(-1, -2) / d_h ** 0.5                              # (B, h, T, T)
    s = s.masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), float("-inf"))
    o = torch.softmax(s, dim=-1) @ v                                      # (B, h, T, d_h)
    return o.transpose(1, 2).reshape(B, T, D) @ a.o_proj.weight.T


def swiglu(x, f):                             # §3: down(SiLU(gate(x)) ⊙ up(x)), bias 없음
    g = x @ f.gate_proj.weight.T
    return (g * torch.sigmoid(g) * (x @ f.up_proj.weight.T)) @ f.down_proj.weight.T


def layer(x, L, cfg, cos, sin):               # pre-norm block
    eps = cfg.rms_norm_eps
    x = x + attention(rms_norm(x, L.input_layernorm.weight, eps), L.self_attn,
                      cfg.num_attention_heads, cfg.num_key_value_heads, cos, sin)
    return x + swiglu(rms_norm(x, L.post_attention_layernorm.weight, eps), L.mlp)


def main():
    logging.disable_progress_bar()
    tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
    model = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32,
                                                 attn_implementation="sdpa").eval()
    cfg = model.config
    ids = tok(TEXT, return_tensors="pt")["input_ids"]
    T, D, h = ids.size(1), cfg.hidden_size, cfg.num_attention_heads
    base = cfg.rope_parameters["rope_theta"]
    print("config:", D, cfg.num_hidden_layers, h, cfg.num_key_value_heads, cfg.intermediate_size,
          cfg.rms_norm_eps, base, cfg.hidden_act, cfg.rope_parameters["rope_type"])
    with torch.no_grad():
        out = model(ids, output_hidden_states=True)
        cos, sin = rope_cos_sin(T, D // h, base)
        y0 = layer(out.hidden_states[0], model.model.layers[0], cfg, cos, sin)
        print("token", T, "layer 0 출력 shape", tuple(y0.shape))
        print("layer 0 최대 차이", (y0 - out.hidden_states[1]).abs().max().item(),
              "| 출력 값의 최대 크기", out.hidden_states[1].abs().max().item())
        x = model.model.embed_tokens(ids)
        for L in model.model.layers:
            x = layer(x, L, cfg, cos, sin)
        logits = rms_norm(x, model.model.norm.weight, cfg.rms_norm_eps) @ model.lm_head.weight.T
        print("30 layer + norm + LM head logits 최대 차이", (logits - out.logits).abs().max().item())
        print("다음 token 같음", torch.equal(logits.argmax(-1), out.logits.argmax(-1)))
    eager = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32,
                                                 attn_implementation="eager").eval()
    with torch.no_grad():
        e = eager(ids, output_hidden_states=True)
    print("참고: eager 구현과 sdpa 구현의 layer 0 최대 차이",
          (e.hidden_states[1] - out.hidden_states[1]).abs().max().item(),
          "| 손 계산과 eager의 차이", (y0 - e.hidden_states[1]).abs().max().item())


if __name__ == "__main__":
    main()
