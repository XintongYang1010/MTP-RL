AutoMTP For SGLang
核心思路
在投机解码生成过程中，用一个轻量的adapter head，预测当前投机生成的token能否被主模型接收，若可以，那么继续生成，否则停止生成
目的
实现 spec_decoding 的自动停止 + token level的 num_spec_tokens 自适应配置，提高吞吐量和生成速度
伪代码
while do_generate:
    ...
    stop_head = AutoMTPStopHead(...)
    draft_tokens = []
    for i in range(0, num_spec_tokens):
        # 1. 常规投机采样生成 draft_token
        draft_token = mtp(...)
        # 2. 由 stop_head 预测当前生成的 draft_token 能否被主模型接收
        should_stop = stop_head.should_stop(hidden_state, logits)
        # 3. 不能接收，则直接终止投机采样过程
        if should_stop:
            break
    draft_tokens.append(draft_token)

    # 4. 主模型验证
    proposed_tokens = main_model.verify(draft_tokens)
...
与常规投机解码流程相比，仅增加了 第2、3步。我们希望能够在 sglang （或vllm）里面实现上述算法流程
AutoMTP权重
目前有两个模型的AutoMTP权重：1. Qwen3-8B对应的Eagle3；2. Qwen3-Next-80B-Instruct对应的mtp module
Qwen3-8B对应的Eagle3我上传了完整的mtp module：zacks917/Qwen3-8B-SH
Qwen3-Next-80B-Instruct：zacks917/Qwen3-80B-Next-Instruct-SH
Qwen3-Next-80B-Instruct由于模型本体较大，请结合下述AutoMTP权重使用脚本进行合并和分离
AutoMTP权重使用脚本
详见zacks917/Qwen3-80B-Next-Instruct-SH/merge_autodeco.py脚本内example，该脚本功能为在base model上抽取或合并AutoMTPStopHead权重
AutoMTP结构定义
class AutoMTPStopHead(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(hidden_size + 1, hidden_size + 1, bias=False),
            nn.SiLU(),
            nn.Linear(hidden_size + 1, hidden_size + 1, bias=False)
        )
        self.norm =  Qwen3RMSNorm(hidden_size=hidden_size + 1)
        self.classifier = nn.Linear(hidden_size + 1, 1, bias=False)
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.proj(hidden_states) + hidden_states
        hidden_states = self.norm(hidden_states)
        logits_output = self.classifier(hidden_states)
        return logits_output

    def should_stop(
        self,
        hidden_states: torch.Tensor,
        logits: torch.Tensor,
    ) -> torch.Tensor:
        # Compute entropy using torch.special.entr (更高效的 CUDA 实现)
        # entr(p) = -p * log(p)，所以 entropy = sum(entr(p))
        probs = torch.nn.functional.softmax(logits.float(), dim=-1)
        entropy = torch.special.entr(probs).sum(dim=-1, keepdim=True)  
        entropy = entropy.to(hidden_states.dtype)
        
        hidden_states = torch.cat([hidden_states, entropy], dim=-1)

        stop_logits = self.adapter(hidden_states)  
        stop_prob = torch.sigmoid(stop_logits).squeeze(-1)
        
        return True if stop_prob >= 0.5 else False

class Qwen3RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps: float = 1e-6) -> None:
        """
        Qwen3RMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

AutoMTP的 input params 定义 和 output 定义
推理时调用AutoMTPStopHead类的should_stop方法；
1.input 为hiddenstate [1, hidden_size]和logits[1, vocab_size]，考虑到一个batch之内cases的预测不同，目前只支持1；
2.output为bool值，True即应该停止，False则继续propose
