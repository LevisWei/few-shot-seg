"""DiCo-CLIP with BSRM visual-visual and DRSP visual-text priors."""

import torch
from torch import nn
import torch.nn.functional as F
from model.Transformer import Transformer
import model.resnet as models
from model.PSPNet import OneModel as PSPNet
from einops import rearrange
from utils import parse_xml_to_dict, scoremap2bbox

# add
import clip
import math
from model.get_cam import get_img_cam
from pytorch_grad_cam import GradCAM
from clip.clip_text import new_class_names, new_class_names_coco

def zeroshot_classifier(classnames, templates, model):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with torch.no_grad():
        zeroshot_weights = []
        for classname in classnames:
            texts = [template.format(classname) for template in templates] #format with class
            texts = clip.tokenize(texts).to(device) #tokenize
            class_embeddings = model.encode_text(texts) #embed with text encoder
            class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
            class_embedding = class_embeddings.mean(dim=0)
            class_embedding /= class_embedding.norm()
            zeroshot_weights.append(class_embedding)
        zeroshot_weights = torch.stack(zeroshot_weights, dim=1).to(device)
    return zeroshot_weights.t()

def Weighted_GAP(supp_feat, mask):
    supp_feat = supp_feat * mask
    feat_h, feat_w = supp_feat.shape[-2:][0], supp_feat.shape[-2:][1]
    area = F.avg_pool2d(mask, (supp_feat.size()[2], supp_feat.size()[3])) * feat_h * feat_w + 0.0005
    supp_feat = F.avg_pool2d(input=supp_feat, kernel_size=supp_feat.shape[-2:]) * feat_h * feat_w / area
    return supp_feat


def get_similarity(q, s, mask):
    if len(mask.shape) == 3:
        mask = mask.unsqueeze(1)
    mask = F.interpolate((mask == 1).float(), q.shape[-2:])
    cosine_eps = 1e-7
    s = s * mask
    bsize, ch_sz, sp_sz, _ = q.size()[:]
    tmp_query = q
    tmp_query = tmp_query.contiguous().view(bsize, ch_sz, -1)
    tmp_query_norm = torch.norm(tmp_query, 2, 1, True)
    tmp_supp = s
    tmp_supp = tmp_supp.contiguous().view(bsize, ch_sz, -1).contiguous()
    tmp_supp = tmp_supp.contiguous().permute(0, 2, 1).contiguous()
    tmp_supp_norm = torch.norm(tmp_supp, 2, 2, True)
    similarity = torch.bmm(tmp_supp, tmp_query) / (torch.bmm(tmp_supp_norm, tmp_query_norm) + cosine_eps)
    similarity = similarity.max(1)[0].view(bsize, sp_sz * sp_sz)
    similarity = similarity.view(bsize, 1, sp_sz, sp_sz)
    return similarity


def cos_sim( query_feat_high, tmp_supp_feat, cosine_eps=1e-7):
    q = query_feat_high.flatten(2).transpose(-2, -1)
    s = tmp_supp_feat.flatten(2).transpose(-2, -1)

    tmp_query = q
    tmp_query = tmp_query.contiguous().permute(0, 2, 1)  # [bs, c, h*w]
    tmp_query_norm = torch.norm(tmp_query, 2, 1, True)

    tmp_supp = s
    tmp_supp = tmp_supp.contiguous()
    tmp_supp_norm = torch.norm(tmp_supp, 2, 2, True)

    similarity = torch.bmm(tmp_supp, tmp_query) / (torch.bmm(tmp_supp_norm, tmp_query_norm) + cosine_eps)
    return similarity


def min_max_norm(sim, eps=1e-7):
    sim_min = sim.min(1)[0].unsqueeze(1)
    sim_max = sim.max(1)[0].unsqueeze(1)
    return (sim - sim_min) / (sim_max - sim_min + eps)


def remove_foreground_component(query_tokens, fg_proto, eps=1e-7):
    if fg_proto.dim() == 4:
        fg_proto = fg_proto.view(fg_proto.size(0), fg_proto.size(1), -1).mean(-1)
    query_tokens = F.normalize(query_tokens, dim=-1, eps=eps)
    fg_proto = F.normalize(fg_proto, dim=-1, eps=eps)
    projection = torch.sum(query_tokens * fg_proto.unsqueeze(1), dim=-1, keepdim=True)
    query_residual = query_tokens - projection * fg_proto.unsqueeze(1)
    residual_norm = query_residual.norm(dim=-1, keepdim=True)
    query_residual = query_residual / (residual_norm + eps)
    query_residual = torch.where(
        residual_norm > eps,
        query_residual,
        torch.zeros_like(query_residual)
    )
    return torch.nan_to_num(query_residual, nan=0.0, posinf=0.0, neginf=0.0)


def build_support_background_subspace_response(query_feat, supp_feat, supp_mask, fg_proto,
                                                subspace_rank,
                                                bg_purity_threshold=0.1,
                                                fg_purity_threshold=0.7,
                                                remove_fg_direction=True, eps=1e-7):
    with torch.no_grad():
        bsize, ch_sz, feat_h, feat_w = query_feat.size()
        num_tokens = feat_h * feat_w
        bg_response = query_feat.new_zeros(bsize, num_tokens)
        reliability = query_feat.new_zeros(bsize)
        pure_bg_ratio = query_feat.new_zeros(bsize)
        pure_fg_ratio = query_feat.new_zeros(bsize)

        query_tokens = query_feat.flatten(2).transpose(1, 2).contiguous()
        supp_tokens = supp_feat.flatten(2).transpose(1, 2).contiguous()
        supp_occupancy = supp_mask.flatten(2).squeeze(1)
        supp_bg_mask = supp_occupancy <= float(bg_purity_threshold)
        supp_fg_mask = supp_occupancy >= float(fg_purity_threshold)
        pure_bg_ratio.copy_(supp_bg_mask.float().mean(1))
        pure_fg_ratio.copy_(supp_fg_mask.float().mean(1))

        if remove_fg_direction:
            # Use the same support GT foreground prototype to place support
            # background tokens and query tokens in a shared
            # foreground-orthogonal feature space before SVD and projection.
            query_residual = remove_foreground_component(query_tokens, fg_proto, eps)
            supp_residual = remove_foreground_component(supp_tokens, fg_proto, eps)
        else:
            query_residual = F.normalize(query_tokens, dim=-1, eps=eps)
            supp_residual = F.normalize(supp_tokens, dim=-1, eps=eps)

        for b_idx in range(bsize):
            selected_mask = supp_bg_mask[b_idx].bool()
            foreground_mask = supp_fg_mask[b_idx].bool()
            selected_count = int(selected_mask.sum().item())
            foreground_count = int(foreground_mask.sum().item())
            if selected_count < 2 or foreground_count < 1:
                continue

            bg_tokens = supp_residual[b_idx, selected_mask, :]
            fg_tokens = supp_residual[b_idx, foreground_mask, :]
            effective_rank = min(int(subspace_rank), selected_count, ch_sz)
            if effective_rank < 1:
                continue

            try:
                _, singular_values, vh = torch.linalg.svd(bg_tokens, full_matrices=False)
            except RuntimeError:
                continue

            if (not torch.isfinite(singular_values).all()) or (not torch.isfinite(vh).all()):
                continue

            basis = vh[:effective_rank]
            projection = query_residual[b_idx] @ basis.transpose(0, 1)
            bg_energy = torch.sum(projection ** 2, dim=-1).clamp(0.0, 1.0)
            bg_response[b_idx] = bg_energy

            # Trust the support BG subspace only when it responds more strongly
            # to support BG tokens than to support FG tokens. This preserves the
            # original rank-r projection and only controls its suppression strength.
            support_bg_energy = torch.sum(
                (bg_tokens @ basis.transpose(0, 1)) ** 2, dim=-1
            ).mean()
            support_fg_energy = torch.sum(
                (fg_tokens @ basis.transpose(0, 1)) ** 2, dim=-1
            ).mean()
            reliability[b_idx] = (
                (support_bg_energy - support_fg_energy) /
                (support_bg_energy + support_fg_energy + eps)
            ).clamp(0.0, 1.0)

        bg_response = torch.nan_to_num(
            bg_response, nan=0.0, posinf=0.0, neginf=0.0
        ).clamp(0.0, 1.0)
        reliability = torch.nan_to_num(
            reliability, nan=0.0, posinf=0.0, neginf=0.0
        ).clamp(0.0, 1.0)
        return bg_response, reliability, pure_bg_ratio, pure_fg_ratio


def generate_support_subspace_prior(query_feat_10, query_feat_11,
                                    supp_feat_list_10, supp_feat_list_11,
                                    mask_list, fts_size,
                                    supp_subspace_rank=4,
                                    supp_bg_purity_threshold=0.1,
                                    supp_fg_purity_threshold=0.7,
                                    supp_use_reliability_gating=True,
                                    supp_use_dual_layer_subspace_fusion=True,
                                    supp_remove_fg_direction=False,
                                    eps=1e-7):
    """Generate the foreground prior using only the support BG subspace."""
    bsize, _, feat_h, feat_w = query_feat_10.size()
    num_tokens = feat_h * feat_w
    fg_corr_list = []
    corr_list = []
    shot_reliability_list = []

    debug_stats = {
        'selected_bg_ratio': [],
        'selected_fg_ratio': [],
        'subspace_reliability': [],
        'bg_response_mean': [],
        'fg_norm_mean': [],
        'corr_mean': [],
        'layer_11_fusion_weight': [],
    }
    if supp_use_dual_layer_subspace_fusion:
        debug_stats.update({
            'bg_response_10_mean': [],
            'bg_response_11_mean': [],
            'corr_10_mean': [],
            'corr_11_mean': [],
            'reliability_10': [],
            'reliability_11': [],
        })

    def build_layer_prior(query_feat, supp_feat, supp_mask, fg_proto):
        bg_response, reliability, pure_bg_ratio, pure_fg_ratio = \
            build_support_background_subspace_response(
            query_feat,
            supp_feat,
            supp_mask,
            fg_proto,
            supp_subspace_rank,
            bg_purity_threshold=supp_bg_purity_threshold,
            fg_purity_threshold=supp_fg_purity_threshold,
            remove_fg_direction=supp_remove_fg_direction,
            eps=eps
        )
        bg_response = torch.nan_to_num(
            bg_response, nan=0.0, posinf=0.0, neginf=0.0
        ).clamp(0.0, 1.0)

        fg_raw = cos_sim(query_feat, fg_proto, eps).max(1)[0]
        fg_raw = fg_raw.view(bsize, num_tokens)
        fg_norm = torch.nan_to_num(
            min_max_norm(fg_raw, eps), nan=0.0, posinf=0.0, neginf=0.0
        ).clamp(0.0, 1.0).view(bsize, 1, feat_h, feat_w)
        if supp_use_reliability_gating:
            reliability_map = reliability.view(bsize, 1, 1, 1)
        else:
            reliability_map = torch.ones_like(reliability).view(
                bsize, 1, 1, 1
            )
        corr = torch.nan_to_num(
            fg_norm * (
                1.0 - reliability_map *
                bg_response.view(bsize, 1, feat_h, feat_w)
            ),
            nan=0.0, posinf=0.0, neginf=0.0
        ).clamp(0.0, 1.0)
        return (bg_response, fg_norm, corr, reliability,
                pure_bg_ratio, pure_fg_ratio)

    for shot_idx, (supp_feat_10, supp_feat_11) in enumerate(zip(
            supp_feat_list_10, supp_feat_list_11)):
        supp_h_11, supp_w_11 = supp_feat_11.shape[-2:]
        mask_11 = F.adaptive_avg_pool2d(
            mask_list[shot_idx].float(),
            output_size=(supp_h_11, supp_w_11)
        )
        fg_proto_11 = Weighted_GAP(supp_feat_11, mask_11)
        (bg_response_11, fg_norm_11, corr_11, reliability_11,
         pure_bg_ratio_11, pure_fg_ratio_11) = build_layer_prior(
             query_feat_11, supp_feat_11, mask_11, fg_proto_11
         )

        debug_stats['bg_response_mean'].append(bg_response_11.mean())
        debug_stats['fg_norm_mean'].append(fg_norm_11.mean())
        debug_stats['corr_mean'].append(corr_11.mean())

        if supp_use_dual_layer_subspace_fusion:
            supp_h_10, supp_w_10 = supp_feat_10.shape[-2:]
            mask_10 = F.adaptive_avg_pool2d(
                mask_list[shot_idx].float(),
                output_size=(supp_h_10, supp_w_10)
            )
            fg_proto_10 = Weighted_GAP(supp_feat_10, mask_10)
            (bg_response_10, fg_norm_10, corr_10, reliability_10,
             pure_bg_ratio_10, pure_fg_ratio_10) = build_layer_prior(
                 query_feat_10, supp_feat_10, mask_10, fg_proto_10
             )

            reliability_sum = reliability_10 + reliability_11
            layer_11_weight = torch.where(
                reliability_sum > eps,
                reliability_11 / (reliability_sum + eps),
                torch.full_like(reliability_sum, 0.5)
            ).view(bsize, 1, 1, 1)
            layer_10_weight = 1.0 - layer_11_weight
            fg_norm = (
                layer_10_weight * fg_norm_10 +
                layer_11_weight * fg_norm_11
            )
            corr = (
                layer_10_weight * corr_10 +
                layer_11_weight * corr_11
            )
            reliability = (
                layer_10_weight.view(bsize) * reliability_10 +
                layer_11_weight.view(bsize) * reliability_11
            )
            pure_bg_ratio = (
                layer_10_weight.view(bsize) * pure_bg_ratio_10 +
                layer_11_weight.view(bsize) * pure_bg_ratio_11
            )
            pure_fg_ratio = (
                layer_10_weight.view(bsize) * pure_fg_ratio_10 +
                layer_11_weight.view(bsize) * pure_fg_ratio_11
            )

            debug_stats['layer_11_fusion_weight'].append(
                layer_11_weight.mean()
            )
            debug_stats['bg_response_10_mean'].append(bg_response_10.mean())
            debug_stats['bg_response_11_mean'].append(bg_response_11.mean())
            debug_stats['corr_10_mean'].append(corr_10.mean())
            debug_stats['corr_11_mean'].append(corr_11.mean())
            debug_stats['reliability_10'].append(reliability_10.mean())
            debug_stats['reliability_11'].append(reliability_11.mean())
        else:
            fg_norm = fg_norm_11
            corr = corr_11
            reliability = reliability_11
            pure_bg_ratio = pure_bg_ratio_11
            pure_fg_ratio = pure_fg_ratio_11
            debug_stats['layer_11_fusion_weight'].append(
                query_feat_10.new_tensor(1.0)
            )

        debug_stats['selected_bg_ratio'].append(pure_bg_ratio.mean())
        debug_stats['selected_fg_ratio'].append(pure_fg_ratio.mean())
        debug_stats['subspace_reliability'].append(reliability.mean())
        shot_reliability_list.append(torch.nan_to_num(
            reliability, nan=0.0, posinf=0.0, neginf=0.0
        ).clamp(0.0, 1.0))

        fg_norm = F.interpolate(
            fg_norm, size=fts_size, mode='bilinear', align_corners=True
        )
        corr = F.interpolate(
            corr, size=fts_size, mode='bilinear', align_corners=True
        )
        fg_corr_list.append(torch.nan_to_num(
            fg_norm, nan=0.0, posinf=0.0, neginf=0.0
        ).clamp(0.0, 1.0))
        corr_list.append(torch.nan_to_num(
            corr, nan=0.0, posinf=0.0, neginf=0.0
        ).clamp(0.0, 1.0))

    # Keep a uniform floor so support-only reliability cannot dominate shot fusion.
    shot_scores = 1.0 + torch.stack(shot_reliability_list, dim=1)
    shot_weights = shot_scores / shot_scores.sum(dim=1, keepdim=True)
    shot_weights = shot_weights.unsqueeze(-1).unsqueeze(-1)
    # Use the same weights for both channels to preserve their paired meaning.
    fg_corr = (torch.cat(fg_corr_list, dim=1) * shot_weights).sum(1, keepdim=True)
    corr = (torch.cat(corr_list, dim=1) * shot_weights).sum(1, keepdim=True)
    fg_corr = torch.nan_to_num(
        fg_corr, nan=0.0, posinf=0.0, neginf=0.0
    ).clamp(0.0, 1.0)
    corr = torch.nan_to_num(
        corr, nan=0.0, posinf=0.0, neginf=0.0
    ).clamp(0.0, 1.0)

    debug_stats = {
        key: torch.stack(value).mean()
        if len(value) > 0 else query_feat_10.new_tensor(0.0)
        for key, value in debug_stats.items()
    }
    debug_stats['supp_subspace_rank'] = query_feat_10.new_tensor(
        float(supp_subspace_rank)
    )
    debug_stats['bg_purity_threshold'] = query_feat_10.new_tensor(
        float(supp_bg_purity_threshold)
    )
    debug_stats['fg_purity_threshold'] = query_feat_10.new_tensor(
        float(supp_fg_purity_threshold)
    )
    debug_stats['reliability_gating_enabled'] = query_feat_10.new_tensor(
        float(supp_use_reliability_gating)
    )
    debug_stats['dual_layer_fusion_enabled'] = query_feat_10.new_tensor(
        float(supp_use_dual_layer_subspace_fusion)
    )
    debug_stats['remove_fg_direction_enabled'] = query_feat_10.new_tensor(
        float(supp_remove_fg_direction)
    )
    return fg_corr, corr, debug_stats


def get_gram_matrix(fea):
    b, c, h, w = fea.shape
    fea = fea.reshape(b, c, h * w)  # C*N
    fea_T = fea.permute(0, 2, 1)  # N*C
    fea_norm = fea.norm(2, 2, True)
    fea_T_norm = fea_T.norm(2, 1, True)
    gram = torch.bmm(fea, fea_T) / (torch.bmm(fea_norm, fea_T_norm) + 1e-7)  # C*C
    return gram


def get_vgg16_layer(model):
    layer0_idx = range(0, 7)
    layer1_idx = range(7, 14)
    layer2_idx = range(14, 24)
    layer3_idx = range(24, 34)
    layer4_idx = range(34, 43)
    layers_0 = []
    layers_1 = []
    layers_2 = []
    layers_3 = []
    layers_4 = []
    for idx in layer0_idx:
        layers_0 += [model.features[idx]]
    for idx in layer1_idx:
        layers_1 += [model.features[idx]]
    for idx in layer2_idx:
        layers_2 += [model.features[idx]]
    for idx in layer3_idx:
        layers_3 += [model.features[idx]]
    for idx in layer4_idx:
        layers_4 += [model.features[idx]]
    layer0 = nn.Sequential(*layers_0)
    layer1 = nn.Sequential(*layers_1)
    layer2 = nn.Sequential(*layers_2)
    layer3 = nn.Sequential(*layers_3)
    layer4 = nn.Sequential(*layers_4)
    return layer0, layer1, layer2, layer3, layer4


def reshape_transform(tensor, height=28, width=28):
    tensor = tensor.permute(1, 0, 2)
    result = tensor[:, 1:, :].reshape(tensor.size(0), height, width, tensor.size(2))

    # Bring the channels to the first dimension,
    # like in CNNs.
    result = result.transpose(2, 3).transpose(1, 2)
    return result

class DiCoCLIP(nn.Module):
    def __init__(self, args, cls_type=None):
        super(DiCoCLIP, self).__init__()

        self.cls_type = cls_type  # 'Base' or 'Novel'
        self.dataset = args.data_set
        if self.dataset == 'pascal':
            self.base_classes = 15
        elif self.dataset == 'coco':
            self.base_classes = 60
        self.low_fea_id = args.low_fea[-1]

        assert args.layers in [50, 101, 152]
        from torch.nn import BatchNorm2d as BatchNorm
        self.criterion = nn.CrossEntropyLoss(ignore_index=args.ignore_label)
        self.shot = args.shot
        self.vgg = args.vgg
        # -------- Support-only background subspace settings --------
        # All tunable parameters for this branch are kept in this block.
        self.supp_bg_subspace_rank = 4
        self.supp_bg_purity_threshold = 0.10
        self.supp_fg_purity_threshold = 0.50
        self.supp_use_reliability_gating = True
        self.supp_use_dual_layer_subspace_fusion = True
        self.supp_remove_fg_direction = False

        assert 0.0 <= self.supp_bg_purity_threshold < \
            self.supp_fg_purity_threshold <= 1.0
        assert self.supp_bg_subspace_rank >= 1

        # debug
        self.debug_bsrm = False
        models.BatchNorm = BatchNorm

        PSPNet_ = PSPNet(args)
        new_param = torch.load(args.pre_weight, map_location=torch.device('cpu'))['state_dict']
        try:
            PSPNet_.load_state_dict(new_param)
        except RuntimeError:
            for key in list(new_param.keys()):
                new_param[key[7:]] = new_param.pop(key)
            PSPNet_.load_state_dict(new_param)
        self.layer0, self.layer1, self.layer2, self.layer3, self.layer4 = PSPNet_.layer0, PSPNet_.layer1, PSPNet_.layer2, PSPNet_.layer3, PSPNet_.layer4
        self.ppm = PSPNet_.ppm
        self.cls = nn.Sequential(PSPNet_.cls[0], PSPNet_.cls[1])
        self.base_learnear = nn.Sequential(PSPNet_.cls[2], PSPNet_.cls[3], PSPNet_.cls[4])

        if self.vgg:
            fea_dim = 512 + 256
        else:
            fea_dim = 1024 + 512
        #
        self.down_supp = nn.Sequential(
            nn.Conv2d(fea_dim, 256, kernel_size=1, padding=0, bias=False),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=0.5)
        )
        self.down_query = nn.Sequential(
            nn.Conv2d(fea_dim, 256, kernel_size=1, padding=0, bias=False),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=0.5)
        )

        channel = 516
        self.query_merge = nn.Sequential(
            nn.Conv2d(channel, 64, kernel_size=1, padding=0, bias=False),
            nn.ReLU(inplace=True),
        )

        self.supp_merge = nn.Sequential(
            nn.Conv2d(512, 64, kernel_size=1, padding=0, bias=False),
            nn.ReLU(inplace=True),
        )

        self.transformer = Transformer(shot=self.shot, vvp_channels=2)

        self.gram_merge = nn.Conv2d(2, 1, kernel_size=1, bias=False)
        self.gram_merge.weight = nn.Parameter(torch.tensor([[1.0], [0.0]]).reshape_as(self.gram_merge.weight))

        # Learner Ensemble
        self.cls_merge = nn.Conv2d(2, 1, kernel_size=1, bias=False)
        self.cls_merge.weight = nn.Parameter(torch.tensor([[1.0], [0.0]]).reshape_as(self.cls_merge.weight))

        # K-Shot Reweighting
        if args.shot > 1:
            self.kshot_trans_dim = args.kshot_trans_dim
            if self.kshot_trans_dim == 0:
                self.kshot_rw = nn.Conv2d(self.shot, self.shot, kernel_size=1, bias=False)
                self.kshot_rw.weight = nn.Parameter(torch.ones_like(self.kshot_rw.weight) / args.shot)
            else:
                self.kshot_rw = nn.Sequential(
                    nn.Conv2d(self.shot, self.kshot_trans_dim, kernel_size=1),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(self.kshot_trans_dim, self.shot, kernel_size=1))

        # add
        self.annotation_root = args.annotation_root
        self.clip_model, _ = clip.load(args.clip_path)

        if self.dataset == 'pascal':
            self.bg_text_features = zeroshot_classifier(new_class_names, ['a photo without {}.'],
                                                        self.clip_model)
            self.fg_text_features = zeroshot_classifier(new_class_names, ['a photo of {}.'],
                                                        self.clip_model)
        elif self.dataset == 'coco':
            self.bg_text_features = zeroshot_classifier(new_class_names_coco, ['a photo without {}.'],
                                                        self.clip_model)
            self.fg_text_features = zeroshot_classifier(new_class_names_coco, ['a photo of {}.'],
                                                        self.clip_model)

    def forward(self, x, x_cv2, que_name, class_name, y_m=None, y_b=None, s_x=None, s_y=None, cat_idx=None):
        mask = rearrange(s_y, "b n h w -> (b n) 1 h w")
        mask = (mask == 1).float()
        bs = x.shape[0]
        h, w = x.shape[-2:]
        s_x = rearrange(s_x, "b n c h w -> (b n) c h w")

        # extract the cnn features
        _, _, query_feat_2, query_feat_3, query_feat_4, query_feat_5 = self.extract_feats(x)
        supp_feat_0, supp_feat_1, supp_feat_2, supp_feat_3, supp_feat_4, supp_feat_5 = self.extract_feats(s_x, mask)
        # print(f"query_feat_4 shape: {query_feat_4.shape}")
        # print(f"query_feat_5 shape: {query_feat_5.shape}")

        supp_feat_cnn = torch.cat([supp_feat_3, supp_feat_2], 1)
        supp_feat_cnn = self.down_supp(supp_feat_cnn)
        query_feat_cnn = torch.cat([query_feat_3, query_feat_2], 1)
        query_feat_cnn = self.down_query(query_feat_cnn)
        fts_size = query_feat_cnn.size()[-2:]
        # print(f"fts_size shape: {fts_size}")

        supp_feat_item = eval('supp_feat_' + self.low_fea_id)
        supp_feat_item = rearrange(supp_feat_item, "(b n) c h w -> b n c h w", n=self.shot)
        supp_feat_list_ori = [supp_feat_item[:, i, ...] for i in range(self.shot)]

        # extract the clip features
        tmp_supp_clip_fts, supp_attn_maps = self.clip_model.encode_image(s_x, h, w, extract=True)[:]
        tmp_que_clip_fts, que_attn_maps = self.clip_model.encode_image(x, h, w, extract=True)[:]

        supp_clip_fts = [ss[1:, :, :] for ss in tmp_supp_clip_fts]
        que_clip_fts = [ss[1:, :, :] for ss in tmp_que_clip_fts]

        tmp_supp_clip_feat_all = [ss.permute(1, 2, 0) for ss in supp_clip_fts]
        supp_clip_feat_all = [aw.reshape(
            tmp_supp_clip_feat_all[0].shape[0], tmp_supp_clip_feat_all[0].shape[1], int(math.sqrt(tmp_supp_clip_feat_all[0].shape[2])),
            int(math.sqrt(tmp_supp_clip_feat_all[0].shape[2]))).float()
            for aw in tmp_supp_clip_feat_all]

        tmp_que_clip_feat_all = [qq.permute(1, 2, 0) for qq in que_clip_fts]
        que_clip_feat_all = [aw.reshape(
            tmp_que_clip_feat_all[0].shape[0], tmp_que_clip_feat_all[0].shape[1], int(math.sqrt(tmp_que_clip_feat_all[0].shape[2])),
            int(math.sqrt(tmp_que_clip_feat_all[0].shape[2]))).float()
            for aw in tmp_que_clip_feat_all]

        # print(f"que_clip_feat_all[10] shape: {que_clip_feat_all[10].shape}")
        # print(f"que_clip_feat_all[11] shape: {que_clip_feat_all[11].shape}")

        supp_clip_feat_all = [rearrange(ss, "(b n) c h w -> b n c h w", n=self.shot) for ss in supp_clip_feat_all]
        mask_list = []
        final_supp_list_10 = []
        final_supp_list_11 = []
        for i in range(self.shot):
            # Keep the original binary support mask. Each CLIP layer converts
            # it once to patch occupancy by adaptive average pooling.
            mask_list.append(
                (s_y[:, i, :, :] == 1).float().unsqueeze(1)
            )
            final_supp_list_11.append(supp_clip_feat_all[11][:, i, ...])
            final_supp_list_10.append(supp_clip_feat_all[10][:, i, ...])
        # print(f"ss shape: {[ss.shape for ss in final_supp_list_10]}")

        # BSRM: foreground response and reliability-modulated suppression.
        corr_fg, corr, bsrm_debug_stats = generate_support_subspace_prior(
            que_clip_feat_all[10],
            que_clip_feat_all[11],
            final_supp_list_10,
            final_supp_list_11,
            mask_list,
            fts_size,
            supp_subspace_rank=self.supp_bg_subspace_rank,
            supp_bg_purity_threshold=self.supp_bg_purity_threshold,
            supp_fg_purity_threshold=self.supp_fg_purity_threshold,
            supp_use_reliability_gating=self.supp_use_reliability_gating,
            supp_use_dual_layer_subspace_fusion=self.supp_use_dual_layer_subspace_fusion,
            supp_remove_fg_direction=self.supp_remove_fg_direction,
        )

        clip_similarity = torch.cat([corr_fg, corr], dim=1)
        assert clip_similarity.dim() == 4
        assert clip_similarity.size(1) == 2
        assert torch.isfinite(clip_similarity).all()
        if self.debug_bsrm and bsrm_debug_stats is not None:
            debug_msg = ', '.join([
                '{}={:.6f}'.format(key, value.detach().float().item())
                for key, value in bsrm_debug_stats.items()
            ])
            print('[BSRM] {}'.format(debug_msg))

        # DRSP: preserve both initial and propagated semantic responses.
        target_layers = [self.clip_model.visual.transformer.resblocks[-1].ln_1]
        cam = GradCAM(model=self.clip_model, target_layers=target_layers, reshape_transform=reshape_transform)
        raw_img_cam_list, refined_img_cam_list, attn_weight_list = get_img_cam(
            x_cv2,
            que_name,
            class_name,
            self.clip_model,
            self.bg_text_features,
            self.fg_text_features,
            cam,
            self.annotation_root,
            self.training,
            return_raw_cam=True,
        )
        assert len(raw_img_cam_list) == bs
        assert len(refined_img_cam_list) == bs
        cam_size = (supp_feat_cnn.shape[2], supp_feat_cnn.shape[3])
        raw_img_cam_list = [
            F.interpolate(
                t_img_cam.unsqueeze(0).unsqueeze(0),
                size=cam_size,
                mode='bilinear',
                align_corners=True,
            )
            for t_img_cam in raw_img_cam_list
        ]
        refined_img_cam_list = [
            F.interpolate(
                t_img_cam.unsqueeze(0).unsqueeze(0),
                size=cam_size,
                mode='bilinear',
                align_corners=True,
            )
            for t_img_cam in refined_img_cam_list
        ]

        raw_img_cam = torch.cat(raw_img_cam_list, dim=0)
        refined_img_cam = torch.cat(refined_img_cam_list, dim=0)
        assert raw_img_cam.shape == refined_img_cam.shape
        img_cam = torch.cat([raw_img_cam, refined_img_cam], dim=1)
        assert img_cam.shape == (bs, 2, cam_size[0], cam_size[1])
        assert torch.isfinite(img_cam).all()


        supp_pro = Weighted_GAP(supp_feat_cnn, \
                                F.interpolate(mask, size=(supp_feat_cnn.size(2), supp_feat_cnn.size(3)),
                                              mode='bilinear', align_corners=True))
        supp_feat_bin = supp_pro.repeat(1, 1, supp_feat_cnn.shape[-2], supp_feat_cnn.shape[-1])

        supp_feat = self.supp_merge(torch.cat([supp_feat_cnn, supp_feat_bin],
                                              dim=1))

        # K-Shot Reweighting
        bs = x.shape[0]
        que_gram = get_gram_matrix(eval('query_feat_' + self.low_fea_id))
        norm_max = torch.ones_like(que_gram).norm(dim=(1, 2))
        est_val_list = []
        for supp_item in supp_feat_list_ori:
            supp_gram = get_gram_matrix(supp_item)
            gram_diff = que_gram - supp_gram
            est_val_list.append((gram_diff.norm(dim=(1, 2)) / norm_max).reshape(bs, 1, 1, 1))
        est_val_total = torch.cat(est_val_list, 1)
        if self.shot > 1:
            val1, idx1 = est_val_total.sort(1)
            val2, idx2 = idx1.sort(1)
            weight = self.kshot_rw(val1)
            weight = weight.gather(1, idx2)
            weight_soft = torch.softmax(weight, 1)
        else:
            weight_soft = torch.ones_like(est_val_total)
        est_val = (weight_soft * est_val_total).sum(1, True)  # [bs, 1, 1, 1]

        supp_feat_bin = rearrange(supp_feat_bin, "(b n) c h w -> b n c h w", n=self.shot)
        supp_feat_bin = torch.mean(supp_feat_bin, dim=1)
        query_feat = self.query_merge(torch.cat([query_feat_cnn, supp_feat_bin, img_cam * 10, clip_similarity * 10], dim=1))

        meta_out, weights = self.transformer(query_feat, supp_feat, mask, img_cam, clip_similarity)
        base_out = self.base_learnear(query_feat_5)

        meta_out_soft = meta_out.softmax(1)
        base_out_soft = base_out.softmax(1)

        # Following the implementation of BAM ( https://github.com/chunbolang/BAM )
        meta_map_bg = meta_out_soft[:, 0:1, :, :]
        meta_map_fg = meta_out_soft[:, 1:, :, :]
        if self.training and self.cls_type == 'Base':
            c_id_array = torch.arange(self.base_classes + 1).cuda()
            base_map_list = []
            for b_id in range(bs):
                c_id = cat_idx[0][b_id] + 1
                c_mask = (c_id_array != 0) & (c_id_array != c_id)
                base_map_list.append(base_out_soft[b_id, c_mask, :, :].unsqueeze(0).sum(1, True))
            base_map = torch.cat(base_map_list, 0)
        else:
            base_map = base_out_soft[:, 1:, :, :].sum(1, True)

        map_h, map_w = meta_map_bg.shape[-2], meta_map_bg.shape[-1]
        base_map = F.interpolate(base_map, size=(map_h, map_w), mode='bilinear', align_corners=True)

        est_map = est_val.expand_as(meta_map_fg)

        meta_map_bg = self.gram_merge(torch.cat([meta_map_bg, est_map], dim=1))
        meta_map_fg = self.gram_merge(torch.cat([meta_map_fg, est_map], dim=1))

        merge_map = torch.cat([meta_map_bg, base_map], 1)
        merge_bg = self.cls_merge(merge_map)  # [bs, 1, 60, 60]

        final_out = torch.cat([merge_bg, meta_map_fg], dim=1)

        # Output Part
        meta_out = F.interpolate(meta_out, size=(h, w), mode='bilinear', align_corners=True)
        base_out = F.interpolate(base_out, size=(h, w), mode='bilinear', align_corners=True)
        final_out = F.interpolate(final_out, size=(h, w), mode='bilinear', align_corners=True)

        # Loss
        if self.training:
            main_loss = self.criterion(final_out, y_m.long())
            aux_loss1 = self.criterion(meta_out, y_m.long())
            aux_loss2 = self.criterion(base_out, y_b.long())

            weight_t = (y_m == 1).float()
            weight_t = torch.masked_fill(weight_t, weight_t == 0, -1e9)
            for i, weight in enumerate(weights):
                if i == 0:
                    distil_loss = self.disstil_loss(weight_t, weight)
                else:
                    distil_loss += self.disstil_loss(weight_t, weight)
                weight_t = weight.detach()

            return final_out.max(1)[1], main_loss + aux_loss1, distil_loss / 3, aux_loss2
        else:
            return final_out, meta_out, base_out

    def disstil_loss(self, t, s):
        if t.shape[-2:] != s.shape[-2:]:
            t = F.interpolate(t.unsqueeze(1), size=s.shape[-2:], mode='bilinear').squeeze(1)
        t = rearrange(t, "b h w -> b (h w)")
        s = rearrange(s, "b h w -> b (h w)")
        s = torch.softmax(s, dim=1)
        t = torch.softmax(t, dim=1)
        loss = t * torch.log(t + 1e-12) - t * torch.log(s + 1e-12)
        loss = loss.sum(1).mean()
        return loss

    def get_optim(self, model, args, LR):
        optimizer = torch.optim.AdamW(
            [
                {'params': model.transformer.mix_transformer.parameters()},
                {'params': model.supp_merge.parameters(), "lr": LR * 10},
                {'params': model.query_merge.parameters(), "lr": LR * 10},
                {'params': model.cls_merge.parameters(), "lr": LR * 10},
                {'params': model.down_supp.parameters(), "lr": LR * 10},
                {'params': model.down_query.parameters(), "lr": LR * 10},
                {'params': model.gram_merge.parameters(), "lr": LR * 10},
            ], lr=LR, weight_decay=args.weight_decay, betas=(0.9, 0.999))
        return optimizer

    def freeze_modules(self, model):
        for param in model.layer0.parameters():
            param.requires_grad = False
        for param in model.layer1.parameters():
            param.requires_grad = False
        for param in model.layer2.parameters():
            param.requires_grad = False
        for param in model.layer3.parameters():
            param.requires_grad = False
        for param in model.layer4.parameters():
            param.requires_grad = False
        for param in model.ppm.parameters():
            param.requires_grad = False
        for param in model.cls.parameters():
            param.requires_grad = False
        for param in model.base_learnear.parameters():
            param.requires_grad = False

    def extract_feats(self, x, mask=None):
        results = []
        with torch.no_grad():
            if mask is not None:
                tmp_mask = F.interpolate(mask, size=x.shape[-2], mode='nearest')
                x = x * tmp_mask
            feat = self.layer0(x)
            results.append(feat)
            layers = [self.layer1, self.layer2, self.layer3, self.layer4]
            for _, layer in enumerate(layers):
                feat = layer(feat)
                results.append(feat.clone())
            feat = self.ppm(feat)
            feat = self.cls(feat)
            results.append(feat)
        return results
