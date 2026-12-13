from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn


def build_bio_transition_constraints(
    idx2tag: Dict[int, str],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Tạo mặt nạ chuyển tiếp BIO hợp lệ cho giải mã Viterbi.

    Các chuyển tiếp bị cấm (False):
      - <START> -> I-X (không được bắt đầu câu bằng nhãn I-)
      - O -> I-X       (I-X không được đi ngay sau O)
      - B-X/I-X -> I-Y với X != Y (I-Y phải cùng loại với thực thể liền trước)

    Returns:
        start_allowed: (num_tags,) kiểu bool
        trans_allowed: (num_tags, num_tags) kiểu bool, [i, j] = cho phép từ i -> j
    """
    num_tags = len(idx2tag)
    start_allowed = torch.ones(num_tags, dtype=torch.bool)
    trans_allowed = torch.ones((num_tags, num_tags), dtype=torch.bool)

    for j in range(num_tags):
        tag_j = idx2tag[j]
        if tag_j.startswith("I-"):
            start_allowed[j] = False
            type_j = tag_j[2:]
            for i in range(num_tags):
                tag_i = idx2tag[i]
                if not (tag_i.startswith(("B-", "I-")) and tag_i[2:] == type_j):
                    trans_allowed[i, j] = False

    return start_allowed, trans_allowed


class CRF(nn.Module):
    """Linear-chain CRF tự cài đặt từ đầu (Forward log-sum-exp & Viterbi decoding)."""

    def __init__(
        self,
        num_tags: int,
        idx2tag: Optional[Dict[int, str]] = None,
        constrain_bio: bool = False,
    ) -> None:
        super().__init__()
        if num_tags <= 0:
            raise ValueError(f"num_tags phải > 0, nhận được: {num_tags}")
        self.num_tags = num_tags
        self.constrain_bio = constrain_bio

        # start_transitions[j]: điểm chuyển từ <START> sang nhãn j
        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        # end_transitions[i]: điểm chuyển từ nhãn i sang <END>
        self.end_transitions = nn.Parameter(torch.empty(num_tags))
        # transitions[i, j]: điểm chuyển từ nhãn i (bước t-1) sang nhãn j (bước t)
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))

        # Buffer không lưu vào state_dict (persistent=False) để tương thích 100% checkpoint cũ
        if idx2tag is not None:
            if len(idx2tag) != num_tags:
                raise ValueError(
                    f"len(idx2tag) ({len(idx2tag)}) phải bằng num_tags ({num_tags})"
                )
            start_allowed, trans_allowed = build_bio_transition_constraints(idx2tag)
            self.register_buffer("start_allowed", start_allowed, persistent=False)
            self.register_buffer("trans_allowed", trans_allowed, persistent=False)
        else:
            if constrain_bio:
                raise ValueError("constrain_bio=True bắt buộc phải truyền idx2tag.")
            self.register_buffer("start_allowed", None, persistent=False)
            self.register_buffer("trans_allowed", None, persistent=False)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        nn.init.uniform_(self.end_transitions, -0.1, 0.1)
        nn.init.uniform_(self.transitions, -0.1, 0.1)

    def _compute_gold_score(
        self,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Tính tổng điểm s(x, y) cho chuỗi nhãn đúng của từng câu trong batch.

        Args:
            emissions: (B, T, C)
            tags:      (B, T)
            mask:      (B, T) kiểu bool (True tại token thật, False tại <PAD>)
        Returns:
            score:     (B,)
        """
        batch_size, seq_len = tags.shape
        batch_idx = torch.arange(batch_size, device=emissions.device)
        safe_tags = tags.masked_fill(~mask, 0)

        # Tổng điểm phát xạ P[t, y_t] tại mọi token thật + điểm chuyển từ <START> sang y_0
        emit_scores = emissions.gather(2, safe_tags.unsqueeze(-1)).squeeze(-1)  # (B, T)
        emit_scores = torch.where(mask, emit_scores, torch.zeros_like(emit_scores))
        score = self.start_transitions[safe_tags[:, 0]] + emit_scores.sum(dim=1)

        # Tổng điểm chuyển tiếp A[y_{t-1}, y_t] cho t = 1 .. T-1 (vector hóa, không cần vòng for)
        if seq_len > 1:
            trans_scores = self.transitions[safe_tags[:, :-1], safe_tags[:, 1:]]  # (B, T-1)
            trans_scores = torch.where(mask[:, 1:], trans_scores, torch.zeros_like(trans_scores))
            score = score + trans_scores.sum(dim=1)

        # Điểm kết thúc tại vị trí token thật cuối cùng của mỗi câu: A[y_{L-1}, END]
        last_idx = mask.long().sum(dim=1) - 1
        last_tags = safe_tags[batch_idx, last_idx]
        score = score + self.end_transitions[last_tags]

        return score

    def _compute_log_partition(
        self,
        emissions: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Thuật toán quy hoạch động Forward tính log Z(x) = log sum_y exp(s(x, y)).

        Args:
            emissions: (B, T, C)
            mask:      (B, T) kiểu bool
        Returns:
            log_z:     (B,)
        """
        seq_len = emissions.size(1)

        # Bước t = 0: alpha_0(j) = A[START, j] + P[0, j], shape (B, C)
        alpha = self.start_transitions.unsqueeze(0) + emissions[:, 0]

        for t in range(1, seq_len):
            # broadcast_alpha: (B, C, 1) -> nhãn i ở bước t-1
            # transitions:     (1, C, C) -> A[i, j]
            scores = alpha.unsqueeze(2) + self.transitions.unsqueeze(0)  # (B, C, C)
            next_alpha = torch.logsumexp(scores, dim=1) + emissions[:, t]  # (B, C)

            # Giữ nguyên alpha cũ tại các câu đã kết thúc (mask[:, t] == False)
            alpha = torch.where(mask[:, t].unsqueeze(1), next_alpha, alpha)

        # Cộng điểm chuyển sang <END> và gộp log-sum-exp trên toàn bộ nhãn cuối
        alpha = alpha + self.end_transitions.unsqueeze(0)
        return torch.logsumexp(alpha, dim=1)  # (B,)

    def forward(
        self,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: torch.Tensor,
        reduction: str = "mean",
    ) -> torch.Tensor:
        """Tính hàm mất mát Negative Log-Likelihood: log Z(x) - s(x, y)."""
        if emissions.size(0) == 0 or emissions.size(1) == 0:
            raise ValueError("Batch hoặc chuỗi đầu vào rỗng (B=0 hoặc T=0).")
        mask_bool = mask.bool()
        if not mask_bool[:, 0].all():
            raise ValueError("Token đầu tiên của mọi câu trong batch phải có mask=True.")

        log_partition = self._compute_log_partition(emissions, mask_bool)
        gold_score = self._compute_gold_score(emissions, tags, mask_bool)
        nll = log_partition - gold_score  # (B,), luôn >= 0

        if reduction == "mean":
            return nll.mean()
        if reduction == "sum":
            return nll.sum()
        if reduction == "none":
            return nll
        raise ValueError(f"reduction không hợp lệ: {reduction!r}")

    @torch.no_grad()
    def decode(
        self,
        emissions: torch.Tensor,
        mask: torch.Tensor,
        constrain_bio: Optional[bool] = None,
    ) -> List[List[int]]:
        """Thuật toán quy hoạch động Viterbi tìm chuỗi nhãn tối ưu cho từng câu.

        Nếu `constrain_bio` được bật và CRF có bảng `idx2tag`, các chuyển tiếp BIO
        bất hợp lệ (<START>->I-*, O->I-*, *-X->I-Y với X!=Y) bị phạt -1e4 để đảm bảo
        đầu ra luôn hợp lệ 100% theo chuẩn BIO.

        Returns:
            List[List[int]]: B chuỗi nhãn, mỗi chuỗi có độ dài đúng bằng độ dài thật của câu.
        """
        if emissions.size(0) == 0 or emissions.size(1) == 0:
            raise ValueError("Batch hoặc chuỗi đầu vào rỗng (B=0 hoặc T=0).")
        mask_bool = mask.bool()
        if not mask_bool[:, 0].all():
            raise ValueError("Token đầu tiên (vị trí 0) của mỗi câu phải có mask=True.")
        batch_size, seq_len, _ = emissions.shape
        lengths = mask_bool.long().sum(dim=1)  # (B,)

        use_constraints = self.constrain_bio if constrain_bio is None else constrain_bio
        start_t = self.start_transitions
        trans_t = self.transitions
        if use_constraints and self.start_allowed is not None and self.trans_allowed is not None:
            start_t = start_t.masked_fill(~self.start_allowed, -1e4)
            trans_t = trans_t.masked_fill(~self.trans_allowed, -1e4)

        # Bước t = 0: viterbi_0(j) = A[START, j] + P[0, j], shape (B, C)
        viterbi = start_t.unsqueeze(0) + emissions[:, 0]
        backpointers: List[torch.Tensor] = []

        for t in range(1, seq_len):
            # scores[b, i, j] = viterbi[b, i] + A[i, j]
            scores = viterbi.unsqueeze(2) + trans_t.unsqueeze(0)           # (B, C, C)
            best_prev_scores, best_prev_tags = scores.max(dim=1)           # (B, C), (B, C)
            next_viterbi = best_prev_scores + emissions[:, t]

            viterbi = torch.where(mask_bool[:, t].unsqueeze(1), next_viterbi, viterbi)
            backpointers.append(best_prev_tags)

        # Cộng điểm chuyển sang <END>
        viterbi = viterbi + self.end_transitions.unsqueeze(0)

        # Truy vết ngược (backtracking) theo đúng độ dài thật của từng câu
        best_last_tags = viterbi.argmax(dim=1).cpu().tolist()
        lengths_list = lengths.cpu().tolist()
        bp_cpu = torch.stack(backpointers, dim=0).cpu().tolist() if seq_len > 1 else []

        best_paths: List[List[int]] = []
        for b in range(batch_size):
            sent_len = lengths_list[b]
            best_tag = best_last_tags[b]
            path = [best_tag]

            # backpointers[k] lưu nhãn tốt nhất ở bước k dẫn đến bước k + 1
            for k in range(sent_len - 2, -1, -1):
                best_tag = bp_cpu[k][b][best_tag]
                path.append(best_tag)

            path.reverse()
            best_paths.append(path)

        return best_paths
