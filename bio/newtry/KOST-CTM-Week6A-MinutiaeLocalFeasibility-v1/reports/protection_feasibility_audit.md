# Protection Feasibility Audit

| option | KOST-compatible | storage cost | leakage risk | complexity | recommendation |
| --- | --- | --- | --- | --- | --- |
| A_per_minutia_descriptor_hashing_key_gated_storage | partial | high | medium_high | high | do_not_start_here |
| B_bag_of_local_descriptor_vector_to_KOST_transform | yes | medium | medium | medium | best Week6B prototype if signal exists |
| C_graph_histogram_vector_to_KOST_KG | yes | low | medium_low | low_medium | safe companion branch |
| D_token_level_KOST_KG_with_quorum | yes_but_complex | high | medium_high | very_high | defer_until_local_signal_is_strong |
| E_secure_sketch_or_fuzzy_extractor_wrapper | external_wrapper | medium_high | unknown_until_formalized | very_high | paper-discussion only for now |

No deploy-ready security claim is made in Week6A.
