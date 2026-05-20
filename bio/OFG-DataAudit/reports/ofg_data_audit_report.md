# OFG Data Audit Report

## Executive Decision

Current data is enough for OFG-v0 plumbing and an OFG-v1 small ablation, but not enough for OFG-v2, SSL pretraining, or a final paper main claim without more data or stricter validation. The first OFG experiment should disable geometry augmentation and verify image+prior joint-transform behavior.

## 1. Current Data Volume

- FVC2004core/train: 560 images, 70 fingers, impressions per finger min=8;max=8;mean=8;median=8.
- FVC2004core/test: 240 images, 30 fingers, impressions per finger min=8;max=8;mean=8;median=8.
- FVC2004enhance/train: 3360 images, 70 fingers, impressions per finger min=8;max=8;mean=8;median=8.
- Current R0/Final-D4 train source: FVC2004enhance/train.
- Current R0/Final-D4 test source: FVC2004core/test.
- R0 train_embeddings=3360 match readable real image paths: True.
- R0 test_embeddings=240 match readable real image paths: True.

## 2. Current Dataloader And Transform Flow

- Primary dataset file: /root/autodl-tmp/cui/bio/dataProject/dataset.py.
- Train directory: /root/autodl-tmp/cui/bio/data/processed/FVC2004enhance/train.
- Test directory: /root/autodl-tmp/cui/bio/data/processed/FVC2004core/test.
- Online transform: Image.open(...).convert('RGB') -> transforms.ToTensor -> ImageNet Normalize.
- Train/test online transform difference: No online transform difference detected; train/test differ by source directory..
- Offline augmentation source: /root/autodl-tmp/cui/bio/dataProject/enhance.py.
- Offline augmentation: For each core train image, save _orig and five _augN variants; each variant uses random rotation/translation followed by elastic deformation..

## 3. Does Augmentation Break Orientation Fields?

Yes for cached priors if geometry augmentation is applied independently. The existing enhanced train set was generated with random rotation/translation and elastic deformation. A cached orientation_sin/orientation_cos/quality map from the original image will not match an already warped image unless the prior is generated after the warp or transformed jointly with the image.

Detected geometry risk: high.

## 4. Should OFG First Stage Close Geometry Augmentation?

Yes. OFG-v0/v1 should begin with geometry augmentation disabled. Keep ToTensor and Normalize. Deterministic resize/crop is acceptable only if image and prior share the same coordinate system. Elastic transform should be disabled in OFG-v1 first stage.

## 5. Prior Generation Feasibility

Small-sample structure-tensor prior generation is feasible: True. Debug panels were written under `results/prior_debug_samples/`. The audit generated only small debug images and did not create a full prior cache.

## 6. Is Current Data Enough?

- Task A: OFG-v0 prior generation + dataloader joint-transform test: enough_current_data=True. This is a feasibility and plumbing task; current aligned 224x224 images and small-sample prior audit are sufficient.
- Task B: OFG-v1 4-channel / dual-stream small ablation: enough_current_data=True. Current data is enough for a controlled small ablation, but conclusions should be diagnostic because only 560 original train images are expanded to 3360 by augmentation.
- Task C: OFG-v2 quality-gated attention: enough_current_data=False. Quality-gated attention adds capacity and can overfit the small identity set; current data is suitable for smoke tests, not stable claims.
- Task D: Fingerprint SSL / SupCon pretraining: enough_current_data=False. 3360 train images are mostly generated from 560 originals, which is too small and too correlated for robust SSL/SupCon pretraining.
- Task E: Final paper main-result stability validation: enough_current_data=False. A main claim needs repeated seeds, strict CV or external training data, and the held-out Final-D4 protocol fixed. CTM-Net-v1 did not improve over the source baseline.

## 7. External Data Recommendation

Add FVC2000/FVC2002/FVC2006 first for same-domain pretraining and generalization checks. Add NIST SD300/SD302 or other larger fingerprint corpora when available for orientation-quality learning and SSL-style pretraining. LivDet is better treated as texture/quality robustness data rather than a primary identity-verification training set.

## 8. Fair Final Evaluation

External data must not redefine the current FVC2004/Final-D4 held-out protocol. Use external data for pretraining or auxiliary validation, then return to the current Final-D4 protocol for final EER/unknown/revocation reporting. Any improving OFG checkpoint needs checkpoint-specific security evaluation rather than reused anchors.

## Required Decision Fields

```json
{
  "augmentation_geometry_risk": "high",
  "current_data_enough_for_main_claim": false,
  "current_data_enough_for_ofg_v1": true,
  "current_data_enough_for_ofg_v2": false,
  "current_data_enough_for_ssl": false,
  "current_test_image_count": 240,
  "current_train_image_count": 3360,
  "enhance_data_appears_derived_from_core_train": true,
  "impressions_per_finger_summary": {
    "test": "min=8;max=8;mean=8;median=8",
    "train": "min=8;max=8;mean=8;median=8"
  },
  "prior_generation_feasible": true,
  "r0_replay_alignment": {
    "meta": {
      "cache_reused": false,
      "checkpoint_sha256": "38ab5c61549122181452f8cf36cac1f5b6b9b2df7b64f0b2fee6ad2f93f4c57d",
      "checkpoint_used": "/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth",
      "dataset_source": {
        "test_dir": "/root/autodl-tmp/cui/bio/data/processed/FVC2004core/test",
        "train_dir": "/root/autodl-tmp/cui/bio/data/processed/FVC2004enhance/train"
      },
      "device": "cuda",
      "embedding_source": "prebinary",
      "eval_beta": 31.0,
      "mode": "r0_checkpoint_replay_export",
      "model_info": {
        "checkpoint": "/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth",
        "hash_bit": 1024,
        "missing_keys": [],
        "num_classes": 100,
        "sha256": "38ab5c61549122181452f8cf36cac1f5b6b9b2df7b64f0b2fee6ad2f93f4c57d",
        "source": "/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth",
        "unexpected_keys": []
      },
      "source": "CTM-Net-v1 model_loader.export_r0_replay_embeddings",
      "test_export": {
        "embedding_shape": [
          240,
          1024
        ],
        "num_records": 240,
        "path": "/root/autodl-tmp/cui/bio/CTM-Net-v1/cache/r0_replay/test_embeddings.npz",
        "sha256": "be38cffb082d86a3182d103594e690be0e316cd6ef443704d491553a41a4d46f",
        "source": "/root/autodl-tmp/cui/bio/CTM-Net-v1/cache/r0_replay/test_embeddings.npz"
      },
      "train_export": {
        "embedding_shape": [
          3360,
          1024
        ],
        "num_records": 3360,
        "path": "/root/autodl-tmp/cui/bio/CTM-Net-v1/cache/r0_replay/train_embeddings.npz",
        "sha256": "156c6feff3d01c415b938d75e6c61c3257dc72ec8a0e22e71210cfdb67be9963",
        "source": "/root/autodl-tmp/cui/bio/CTM-Net-v1/cache/r0_replay/train_embeddings.npz"
      }
    },
    "meta_exists": true,
    "meta_path": "/root/autodl-tmp/cui/bio/CTM-Net-v1/cache/r0_replay/meta.json",
    "test_embedding_shape": [
      240,
      1024
    ],
    "test_embeddings_240_match_real_images": true,
    "test_image_path_count": 240,
    "test_image_paths_exist_count": 240,
    "test_image_paths_readable_count": 240,
    "test_labels_shape": [
      240
    ],
    "test_missing_path_examples": [],
    "test_npz": "/root/autodl-tmp/cui/bio/CTM-Net-v1/cache/r0_replay/test_embeddings.npz",
    "test_npz_exists": true,
    "test_unique_fingers_in_npz": 30,
    "train_embedding_shape": [
      3360,
      1024
    ],
    "train_embeddings_3360_match_real_images": true,
    "train_image_path_count": 3360,
    "train_image_paths_exist_count": 3360,
    "train_image_paths_readable_count": 3360,
    "train_labels_shape": [
      3360
    ],
    "train_missing_path_examples": [],
    "train_npz": "/root/autodl-tmp/cui/bio/CTM-Net-v1/cache/r0_replay/train_embeddings.npz",
    "train_npz_exists": true,
    "train_unique_fingers_in_npz": 70
  },
  "recommend_add_external_data": true,
  "recommended_external_data_types": [
    "FVC2000/FVC2002/FVC2006 for same-domain pretraining and generalization",
    "NIST SD300/SD302 for larger fingerprint pretraining and orientation-quality learning",
    "LivDet for texture/quality robustness only, not as the main identity-verification set"
  ],
  "recommended_first_experiment": "OFG-v0 prior generation plus dataloader joint-transform test, followed by OFG-v1 4-channel or dual-stream small ablation with geometry augmentation disabled.",
  "train_test_identity_overlap": {
    "overlap_count": 0,
    "overlap_ids": []
  },
  "unique_test_fingers": 30,
  "unique_train_fingers": 70
}
```

## Key Files

- `results/dataset_inventory.csv`
- `results/dataset_identity_summary.csv`
- `results/train_test_overlap_audit.json`
- `results/image_integrity_audit.json`
- `results/dataloader_transform_audit.json`
- `results/augmentation_risk_report.csv`
- `results/prior_feasibility_summary.csv`
- `results/prior_generation_audit.json`
- `results/dataset_sufficiency_decision.json`
- `results/task_sufficiency_table.csv`
- `results/external_dataset_recommendation.md`
