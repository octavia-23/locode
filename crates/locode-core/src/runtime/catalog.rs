//! Faithful port of `desktop/catalog.ts`: curated model catalog (all 9 entries
//! including GSQ-RCO shared `Q8_0` n-gram shards), quant fit & selection,
//! engine config normalization & blocked-flag stripping, thinking presets,
//! KV-cache fallback planning, mmproj discovery, streaming SHA-256 verification,
//! and shared-shard linking.

pub use crate::desktop_store::memory::*;

use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use thiserror::Error;

pub const CONTEXT_PRESETS: [usize; 7] = [4096, 8192, 16384, 32768, 65536, 131072, 262144];
pub const MIN_CONTEXT: usize = 2048;
pub const MAX_CONTEXT: usize = 262144;

#[derive(Debug, Error)]
pub enum CatalogError {
    #[error("Context size must be an integer between 2048 and 262144 tokens.")]
    InvalidContextSize,
    #[error("Choose a GGUF file.")]
    NotGgufFile,
    #[error("Invalid or unsupported GGUF header.")]
    InvalidGgufHeader,
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelFile {
    pub file: &'static str,
    pub size: u64,
    pub digest: &'static str,
    /// Optional local filename created as a hard link (or copy on cross-volume EXDEV) to this shared shard.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub link_as: Option<&'static str>,
}

impl ModelFile {
    const fn single(file: &'static str, size: u64, digest: &'static str) -> Self {
        Self {
            file,
            size,
            digest,
            link_as: None,
        }
    }

    const fn linked(
        file: &'static str,
        size: u64,
        digest: &'static str,
        link_as: &'static str,
    ) -> Self {
        Self {
            file,
            size,
            digest,
            link_as: Some(link_as),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelQuant {
    pub id: &'static str,
    pub label: &'static str,
    pub size: u64,
    pub parts: &'static [ModelFile],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CatalogModel {
    pub id: &'static str,
    pub name: &'static str,
    pub publisher: &'static str,
    pub repo: &'static str,
    pub revision: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tag: Option<&'static str>,
    pub file: &'static str,
    pub size: u64,
    pub digest: &'static str,
    pub default_quant: &'static str,
    pub quants: &'static [ModelQuant],
}

macro_rules! single_quant {
    ($id:expr, $label:expr, $file:expr, $size:expr, $digest:expr) => {
        ModelQuant {
            id: $id,
            label: $label,
            size: $size,
            parts: &[ModelFile::single($file, $size, $digest)],
        }
    };
}

pub const CATALOG: &[CatalogModel] = &[
    CatalogModel {
        id: "lfm",
        name: "LFM3 1.7B",
        publisher: "Liquid AI",
        repo: "LiquidAI/LFM3-1.7B-GGUF",
        revision: "cd0c74c575b5c416f3011b5b4c298077f26ca8c2",
        tag: None,
        file: "LFM3-1.7B-Q4_K_M.gguf",
        size: 1_099_627_808,
        digest: "3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4",
        default_quant: "Q4_K_M",
        quants: &[
            single_quant!(
                "Q4_K_M",
                "Q4_K_M",
                "LFM3-1.7B-Q4_K_M.gguf",
                1_099_627_808,
                "3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4"
            ),
            single_quant!(
                "Q5_K_M",
                "Q5_K_M",
                "LFM3-1.7B-Q5_K_M.gguf",
                1_258_663_200,
                "41e51fb0be5f472d323055f2734d986d5a2429570973508fa6322f3f07f6d7f3"
            ),
            single_quant!(
                "Q6_K",
                "Q6_K",
                "LFM3-1.7B-Q6_K.gguf",
                1_427_638_304,
                "54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6"
            ),
            single_quant!(
                "Q8_0",
                "Q8_0",
                "LFM3-1.7B-Q8_0.gguf",
                1_846_238_496,
                "8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6"
            ),
        ],
    },
    CatalogModel {
        id: "spark",
        name: "Spark X2.6 4B",
        publisher: "XHToken",
        repo: "XHToken/Spark-X2.6-4B-GGUF",
        revision: "0e4e6b12549606d1612300293597d7ed7bb285c4",
        tag: None,
        file: "Spark-X2.6-4B-Q4_K_M.gguf",
        size: 3_543_441_312,
        digest: "91cb2811aebb47ac916aa619d27d4cdd7f4143106b7917accb8ead4cd7f5cbd9",
        default_quant: "Q4_K_M",
        quants: &[
            single_quant!(
                "Q4_K_M",
                "Q4_K_M",
                "Spark-X2.6-4B-Q4_K_M.gguf",
                3_543_441_312,
                "91cb2811aebb47ac916aa619d27d4cdd7f4143106b7917accb8ead4cd7f5cbd9"
            ),
            single_quant!(
                "Q8_0",
                "Q8_0",
                "Spark-X2.6-4B-Q8_0.gguf",
                4_375_021_824,
                "145c2aa606820663f26ad530b8fc141ed885e2e9ca29f9be7c3bfe8931d58b81"
            ),
        ],
    },
    CatalogModel {
        id: "qwen35-4b",
        name: "Qwen3.5 4B",
        publisher: "Qwen · unsloth",
        repo: "unsloth/Qwen3.5-4B-GGUF",
        revision: "e87f176479d0855a907a41277aca2f8ee7a09523",
        tag: None,
        file: "Qwen3.5-4B-Q4_K_M.gguf",
        size: 2_740_937_888,
        digest: "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4",
        default_quant: "Q4_K_M",
        quants: &[single_quant!(
            "Q4_K_M",
            "Q4_K_M",
            "Qwen3.5-4B-Q4_K_M.gguf",
            2_740_937_888,
            "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4"
        )],
    },
    CatalogModel {
        id: "gemma4-e4b",
        name: "Gemma 4 E4B",
        publisher: "Google · unsloth",
        repo: "unsloth/gemma-4-E4B-it-GGUF",
        revision: "bfc15c382204943c3a8fff0c750b94ae2364d7a3",
        tag: None,
        file: "gemma-4-E4B-it-Q4_K_M.gguf",
        size: 4_977_171_584,
        digest: "85a896a047553e842f25297ee5b031d64ff30147d9c4af17b1e4b394cd1fab87",
        default_quant: "Q4_K_M",
        quants: &[single_quant!(
            "Q4_K_M",
            "Q4_K_M",
            "gemma-4-E4B-it-Q4_K_M.gguf",
            4_977_171_584,
            "85a896a047553e842f25297ee5b031d64ff30147d9c4af17b1e4b394cd1fab87"
        )],
    },
    CatalogModel {
        id: "qwen35-9b",
        name: "Qwen3.5 9B",
        publisher: "Qwen · unsloth",
        repo: "unsloth/Qwen3.5-9B-GGUF",
        revision: "3885219b6810b007914f3a7950a8d1b469d598a5",
        tag: None,
        file: "Qwen3.5-9B-Q4_K_M.gguf",
        size: 5_680_522_464,
        digest: "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8",
        default_quant: "Q4_K_M",
        quants: &[single_quant!(
            "Q4_K_M",
            "Q4_K_M",
            "Qwen3.5-9B-Q4_K_M.gguf",
            5_680_522_464,
            "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8"
        )],
    },
    CatalogModel {
        id: "inkling-2-mini",
        name: "Inkling 2 Mini",
        publisher: "Unsloth",
        repo: "unsloth/Inkling-2-Mini-GGUF",
        revision: "8078d149286eec7193795413b9e0643da6d11fa1",
        tag: None,
        file: "Inkling-2-Mini-UD-Q4_K_M.gguf",
        size: 16_610_544_608,
        digest: "78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae",
        default_quant: "UD-Q4_K_M",
        quants: &[
            single_quant!(
                "UD-IQ1_S",
                "IQ1_S",
                "Inkling-2-Mini-UD-IQ1_S.gguf",
                7_764_293_056,
                "17a7ff34acb0e1fe878309962458e0633172c7f93ffe3b1c4f5f6b317dc317db"
            ),
            single_quant!(
                "UD-IQ2_XXS",
                "IQ2_XXS",
                "Inkling-2-Mini-UD-IQ2_XXS.gguf",
                8_486_237_632,
                "2f953a44281cf861b19ccfdb2ce65f7648e1e92bda4af3729893604fd907c544"
            ),
            single_quant!(
                "UD-Q2_K_XL",
                "Q2_K_XL",
                "Inkling-2-Mini-UD-Q2_K_XL.gguf",
                9_138_716_608,
                "b42841608ea380ddde5a3f1125081357128a3c71b80d006246de4e31292fc6c1"
            ),
            single_quant!(
                "UD-IQ3_XXS",
                "IQ3_XXS",
                "Inkling-2-Mini-UD-IQ3_XXS.gguf",
                11_663_310_784,
                "fd9ccedae17c1bb89744612fbb46730b5275f2a342133d0419776bd1ae311657"
            ),
            single_quant!(
                "UD-Q3_K_XL",
                "Q3_K_XL",
                "Inkling-2-Mini-UD-Q3_K_XL.gguf",
                13_631_779_296,
                "e2d03e8c92ac21cff0e3309b95f40dfd27d1825184f0d2bc09db249797273639"
            ),
            single_quant!(
                "UD-IQ4_XS",
                "IQ4_XS",
                "Inkling-2-Mini-UD-IQ4_XS.gguf",
                15_733_756_512,
                "374970bf6f151fc50da49419751c3e77b82e373a3b9445ded617bd386cd12163"
            ),
            single_quant!(
                "UD-Q4_K_M",
                "Q4_K_M",
                "Inkling-2-Mini-UD-Q4_K_M.gguf",
                16_610_544_608,
                "78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae"
            ),
            single_quant!(
                "UD-Q8_K_XL",
                "Q8_K_XL",
                "Inkling-2-Mini-UD-Q8_K_XL.gguf",
                22_867_452_896,
                "2da51788d43a17e1f033bec420fa83ba9cb87ac1f0130dc9135a4d2ed2678b68"
            ),
        ],
    },
    CatalogModel {
        id: "muse-glimmer-30b",
        name: "Muse Glimmer 1.5 30B",
        publisher: "AtomicChat",
        repo: "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF",
        revision: "e7a89419e5ef0e888720dd2eca9c7e76fdbfb9a2",
        tag: Some("Uncensored"),
        file: "Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf",
        size: 16_935_316_192,
        digest: "8550cacbb313e343263de526873a3b2300da712b92e7600be4e3b1301c7381a3",
        default_quant: "Q4_K_M",
        quants: &[
            single_quant!(
                "AD-IQ2_V2",
                "IQ2_V2",
                "Muse-Glimmer-1.5-30B-Uncensored-AD-IQ2_V2.gguf",
                7_205_246_144,
                "bce1fdcf253b047d99479e6faf8b8d237fc6f003f8414916206ac711e981799b"
            ),
            single_quant!(
                "IQ2_XXS",
                "IQ2_XXS",
                "Muse-Glimmer-1.5-30B-Uncensored-IQ2_XXS.gguf",
                7_955_190_976,
                "e276c981177ad76c800ffddeb91430a5aee8c89acc20f1d4f6dbbc203316d9d6"
            ),
            single_quant!(
                "IQ3_XXS",
                "IQ3_XXS",
                "Muse-Glimmer-1.5-30B-Uncensored-IQ3_XXS.gguf",
                11_142_406_592,
                "ea4ebcef8c4090f1680733495f98aff51dd2eb3728f2d6b9b34c7a1b1d3e81d9"
            ),
            single_quant!(
                "Q3_K_M",
                "Q3_K_M",
                "Muse-Glimmer-1.5-30B-Uncensored-Q3_K_M.gguf",
                13_680_542_176,
                "f0683380ee9dc1b22fcf3d70b9a684ca9561c5fb3e3440a64996e3e09ac20ef3"
            ),
            single_quant!(
                "IQ4_XS",
                "IQ4_XS",
                "Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf",
                15_218_454_464,
                "be1dfc821e7e89b16e372dff19dd22302385d3dde77ecf9c0e4290695734f9c7"
            ),
            single_quant!(
                "Q4_K_M",
                "Q4_K_M",
                "Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf",
                16_935_316_192,
                "8550cacbb313e343263de526873a3b2300da712b92e7600be4e3b1301c7381a3"
            ),
            single_quant!(
                "Q6_K",
                "Q6_K",
                "Muse-Glimmer-1.5-30B-Uncensored-Q6_K.gguf",
                22_867_239_904,
                "090ef24490baf0a13ce916e9e9f0144fe0bd451981b9f0e3cb3a27e76b498ef4"
            ),
            single_quant!(
                "Q8_0",
                "Q8_0",
                "Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf",
                29_612_982_752,
                "804a11de4dda3d941ff43a3e3fb279288d0d5cf27a92a1e0624ec807b3dd20d7"
            ),
        ],
    },
    CatalogModel {
        id: "qwen4-35b-a3b",
        name: "Qwen4 35B A3B",
        publisher: "Qwen · Unsloth",
        repo: "unsloth/Qwen4-35B-A3B-GGUF",
        revision: "3260a77d6f04ad2a5b227b1915b6a1d148140fad",
        tag: Some("MoE · 3B active"),
        file: "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
        size: 35_184_587_040,
        digest: "d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433",
        default_quant: "UD-Q4_K_M",
        quants: &[
            ModelQuant {
                id: "UD-IQ1_S",
                label: "IQ1_S",
                size: 21_272_334_624,
                parts: &[
                    ModelFile::single(
                        "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf",
                        9_752_076_384,
                        "4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee",
                    ),
                    ModelFile::single(
                        "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf",
                        11_520_258_240,
                        "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
                    ),
                ],
            },
            ModelQuant {
                id: "UD-IQ2_XXS",
                label: "IQ2_XXS",
                size: 23_396_782_368,
                parts: &[
                    ModelFile::single(
                        "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
                        11_876_524_128,
                        "a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b",
                    ),
                    ModelFile::single(
                        "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf",
                        11_520_258_240,
                        "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
                    ),
                ],
            },
            ModelQuant {
                id: "UD-Q2_K_XL",
                label: "Q2_K_XL",
                size: 27_681_796_384,
                parts: &[
                    ModelFile::single(
                        "UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf",
                        16_161_538_144,
                        "f24fad17c2c44302e95b501338790ab60b71da283e91460c4222a420cf01d406",
                    ),
                    ModelFile::single(
                        "UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf",
                        11_520_258_240,
                        "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
                    ),
                ],
            },
            ModelQuant {
                id: "UD-Q3_K_XL",
                label: "Q3_K_XL",
                size: 30_881_001_760,
                parts: &[
                    ModelFile::single(
                        "UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf",
                        19_360_743_520,
                        "8f74f0d5a9dda914c5dc2046249002d529cdbb84155559514921779d68b61810",
                    ),
                    ModelFile::single(
                        "UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf",
                        11_520_258_240,
                        "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
                    ),
                ],
            },
            ModelQuant {
                id: "UD-IQ4_XS",
                label: "IQ4_XS",
                size: 32_036_540_704,
                parts: &[
                    ModelFile::single(
                        "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
                        20_516_282_464,
                        "9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832",
                    ),
                    ModelFile::single(
                        "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
                        11_520_258_240,
                        "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
                    ),
                ],
            },
            ModelQuant {
                id: "UD-Q4_K_M",
                label: "Q4_K_M",
                size: 35_184_587_040,
                parts: &[
                    ModelFile::single(
                        "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
                        23_664_328_800,
                        "d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433",
                    ),
                    ModelFile::single(
                        "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
                        11_520_258_240,
                        "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
                    ),
                ],
            },
            ModelQuant {
                id: "UD-Q6_K",
                label: "Q6_K",
                size: 50_947_469_600,
                parts: &[
                    ModelFile::single(
                        "UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf",
                        29_186_981_984,
                        "7a514ffeccea084e8e3713aac9b63f0df1d14c39b2aa806b845ae2645d4d550a",
                    ),
                    ModelFile::single(
                        "UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00002-of-00002.gguf",
                        21_760_487_616,
                        "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e",
                    ),
                ],
            },
            ModelQuant {
                id: "Q8_0",
                label: "Q8_0",
                size: 59_993_231_392,
                parts: &[
                    ModelFile::single(
                        "Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
                        38_232_743_776,
                        "6c05843b3969dfe5cddd363859390cbd3c945442feee71928c03a15ac539ba04",
                    ),
                    ModelFile::single(
                        "Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf",
                        21_760_487_616,
                        "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e",
                    ),
                ],
            },
        ],
    },
    CatalogModel {
        id: "qwen4-35b-a3b-gsq-rco",
        name: "Qwen4 35B A3B GSQ-RCO",
        publisher: "ISTA-DASLab",
        repo: "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
        revision: "5b8788d17dd22efd7ba0b78c05ac2d02ce35a121",
        tag: Some("MoE · shared n-gram"),
        file: "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        size: 37_298_401_760,
        digest: "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033",
        default_quant: "IQ3_XXS",
        quants: &[
            ModelQuant {
                id: "IQ3_XXS",
                label: "IQ3_XXS",
                size: 37_298_401_760,
                parts: &[
                    ModelFile::single(
                        "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
                        15_537_914_144,
                        "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033",
                    ),
                    ModelFile::linked(
                        "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
                        21_760_487_616,
                        "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e",
                        "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf",
                    ),
                ],
            },
            ModelQuant {
                id: "IQ2_S",
                label: "IQ2_S",
                size: 35_146_879_456,
                parts: &[
                    ModelFile::single(
                        "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
                        13_386_391_840,
                        "d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11",
                    ),
                    ModelFile::linked(
                        "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
                        21_760_487_616,
                        "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e",
                        "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf",
                    ),
                ],
            },
        ],
    },
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum QuantFit {
    Gpu,
    Tight,
    Ram,
    Heavy,
}

/// Resolves `quant_id` inside `model`, falling back to `model.default_quant` then the first quant.
pub fn resolve_quant<'a>(model: &'a CatalogModel, quant_id: Option<&str>) -> &'a ModelQuant {
    if let Some(id) = quant_id {
        if let Some(q) = model.quants.iter().find(|q| q.id == id) {
            return q;
        }
    }
    model
        .quants
        .iter()
        .find(|q| q.id == model.default_quant)
        .unwrap_or(&model.quants[0])
}

pub fn find_catalog_model(model_id: &str) -> Option<&'static CatalogModel> {
    CATALOG.iter().find(|m| m.id == model_id)
}

pub fn quant_fit(bytes: u64, ram_mb: f64, vram_mb: f64) -> QuantFit {
    let size_mb = bytes as f64 / 1_048_576.0;
    if vram_mb > 0.0 && size_mb <= vram_mb * 0.8 {
        QuantFit::Gpu
    } else if vram_mb > 0.0 && size_mb <= vram_mb * 0.95 {
        QuantFit::Tight
    } else if ram_mb > 0.0 && size_mb <= ram_mb * 0.72 {
        QuantFit::Ram
    } else {
        QuantFit::Heavy
    }
}

/// Size-only compatibility API. Desktop consumers use `recommendations::rank_quants`.
pub fn recommend_quant(model: &CatalogModel, ram_mb: f64, vram_mb: f64) -> &'static str {
    let default_q = resolve_quant(model, Some(model.default_quant));
    let default_fit = quant_fit(default_q.size, ram_mb, vram_mb);
    if default_fit == QuantFit::Gpu {
        return default_q.id;
    }
    let mut sorted_asc: Vec<&ModelQuant> = model.quants.iter().collect();
    sorted_asc.sort_by_key(|q| q.size);
    if let Some(best_gpu) = sorted_asc
        .iter()
        .rev()
        .find(|q| quant_fit(q.size, ram_mb, vram_mb) == QuantFit::Gpu)
    {
        return best_gpu.id;
    }
    if matches!(default_fit, QuantFit::Tight | QuantFit::Ram) {
        return default_q.id;
    }
    if let Some(best_ram) = sorted_asc.iter().rev().find(|q| {
        matches!(
            quant_fit(q.size, ram_mb, vram_mb),
            QuantFit::Tight | QuantFit::Ram
        )
    }) {
        return best_ram.id;
    }
    sorted_asc[0].id
}

fn file_basename(path: &str) -> &str {
    path.rsplit(['/', '\\']).next().unwrap_or(path)
}

pub fn find_catalog_entry_by_path(
    dir: &Path,
    file_path: &Path,
) -> Option<(&'static CatalogModel, &'static ModelQuant)> {
    for model in CATALOG {
        for quant in model.quants {
            if let Some(primary) = quant.parts.first() {
                if dir.join(file_basename(primary.file)) == file_path {
                    return Some((model, quant));
                }
            }
        }
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PreferredEngine {
    #[default]
    Auto,
    #[serde(rename = "llamacpp")]
    LlamaCpp,
    Strata,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SpeculativeMode {
    Off,
    NgramSimple,
    DraftMtp,
    NgramMod,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvType {
    #[serde(rename = "f16")]
    F16,
    #[serde(rename = "q8_0")]
    Q8_0,
    #[serde(rename = "q4_0")]
    Q4_0,
    #[serde(rename = "q5_1")]
    Q5_1,
    #[serde(rename = "q5_0")]
    Q5_0,
    #[serde(rename = "bf16")]
    Bf16,
}

impl KvType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
            Self::Q5_1 => "q5_1",
            Self::Q5_0 => "q5_0",
            Self::Bf16 => "bf16",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "f16" => Some(Self::F16),
            "q8_0" => Some(Self::Q8_0),
            "q4_0" => Some(Self::Q4_0),
            "q5_1" => Some(Self::Q5_1),
            "q5_0" => Some(Self::Q5_0),
            "bf16" => Some(Self::Bf16),
            _ => None,
        }
    }

    pub fn is_quantized(self) -> bool {
        matches!(self, Self::Q8_0 | Self::Q4_0 | Self::Q5_1 | Self::Q5_0)
    }
}

pub fn is_quantized_kv_type(kv: Option<&str>) -> bool {
    kv.and_then(KvType::parse).is_some_and(KvType::is_quantized)
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preferred_engine: Option<PreferredEngine>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub server_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_gpu_layers: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu_moe_layers: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub threads: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_type_k: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_type_v: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strict_accuracy: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spec_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spec_draft_max: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_budget: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extra_args: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub optimization_mode: Option<OptimizationMode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub batch_size: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ubatch_size: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flash_attn: Option<FlashAttnMode>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NormalizedEngineConfig {
    pub preferred_engine: PreferredEngine,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub server_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_gpu_layers: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu_moe_layers: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub threads: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_type_k: Option<KvType>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_type_v: Option<KvType>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strict_accuracy: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spec_type: Option<SpeculativeMode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spec_draft_max: Option<usize>,
    pub reasoning_budget: i64,
    pub extra_args: Vec<String>,
    pub blocked_extra_args: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub optimization_mode: Option<OptimizationMode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub batch_size: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ubatch_size: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flash_attn: Option<FlashAttnMode>,
    pub key: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FlashAttnCompatibility {
    pub enabled: bool,
    pub forced_for_quantized_kv: bool,
    pub reason: String,
}

pub fn resolve_flash_attn_compatibility(
    backend: &str,
    cache_type_k: Option<KvType>,
    cache_type_v: Option<KvType>,
    requested: Option<FlashAttnMode>,
) -> FlashAttnCompatibility {
    let cpu = backend == "cpu";
    let quant_kv = cache_type_k.is_some_and(KvType::is_quantized)
        || cache_type_v.is_some_and(KvType::is_quantized);
    let req = requested.unwrap_or(FlashAttnMode::Auto);
    if quant_kv {
        return FlashAttnCompatibility {
            enabled: true,
            forced_for_quantized_kv: req == FlashAttnMode::Off,
            reason: if req == FlashAttnMode::Off {
                "Flash attention forced on because quantized KV cache requires it.".to_string()
            } else {
                "Enabled for quantized KV cache.".to_string()
            },
        };
    }
    match req {
        FlashAttnMode::On => FlashAttnCompatibility {
            enabled: true,
            forced_for_quantized_kv: false,
            reason: "Enabled by preset/user.".to_string(),
        },
        FlashAttnMode::Off => FlashAttnCompatibility {
            enabled: false,
            forced_for_quantized_kv: false,
            reason: "Disabled by user.".to_string(),
        },
        FlashAttnMode::Auto if cpu => FlashAttnCompatibility {
            enabled: false,
            forced_for_quantized_kv: false,
            reason: "Auto-disabled on CPU with unquantized f16 KV cache for broader compatibility."
                .to_string(),
        },
        FlashAttnMode::Auto => FlashAttnCompatibility {
            enabled: true,
            forced_for_quantized_kv: false,
            reason: "Enabled on GPU for lower memory and faster prefill.".to_string(),
        },
    }
}

const BLOCKED_VALUE_FLAGS: &[&str] = &[
    "--host",
    "--port",
    "--api-key",
    "--api-key-file",
    "--ssl-key-file",
    "--ssl-cert-file",
    "--cors-allow-origins",
    "--webui-config",
    "--webui-config-file",
    "--log-file",
    "--path",
    "--model",
    "-m",
    "--alias",
    "-a",
    "--mmproj",
    "--model-url",
    "--hf-repo",
    "--hf-file",
];

const BLOCKED_BOOL_FLAGS: &[&str] = &["--webui", "--no-offline", "--webui-mcp-proxy"];

fn flag_name_of(token: &str) -> String {
    let name = token.split('=').next().unwrap_or(token);
    name.to_ascii_lowercase()
}

pub fn strip_blocked_extra_args(args: &[String]) -> (Vec<String>, Vec<String>) {
    let mut allowed = Vec::new();
    let mut blocked = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let token = &args[i];
        let flag = flag_name_of(token);
        let has_inline_value = token.contains('=');
        if BLOCKED_VALUE_FLAGS.contains(&flag.as_str()) {
            blocked.push(flag);
            if !has_inline_value && i + 1 < args.len() && !args[i + 1].starts_with('-') {
                i += 1;
            }
            i += 1;
            continue;
        }
        if BLOCKED_BOOL_FLAGS.contains(&flag.as_str()) {
            blocked.push(flag);
            i += 1;
            continue;
        }
        allowed.push(token.clone());
        i += 1;
    }
    (allowed, blocked)
}

pub fn find_blocked_extra_args(raw: &str) -> Vec<String> {
    strip_blocked_extra_args(&parse_extra_args(Some(raw))).1
}

pub fn parse_extra_args(raw: Option<&str>) -> Vec<String> {
    let Some(s) = raw else {
        return Vec::new();
    };
    let mut args = Vec::new();
    let mut cur = String::new();
    let mut in_quote: Option<char> = None;
    let mut has_token = false;
    for ch in s.chars() {
        match in_quote {
            Some(q) if ch == q => {
                in_quote = None;
            }
            Some(_) => {
                cur.push(ch);
            }
            None if ch == '"' || ch == '\'' => {
                in_quote = Some(ch);
                has_token = true;
            }
            None if ch.is_whitespace() => {
                if has_token {
                    args.push(std::mem::take(&mut cur));
                    has_token = false;
                }
            }
            None => {
                cur.push(ch);
                has_token = true;
            }
        }
    }
    if has_token {
        args.push(cur);
    }
    args
}

fn parse_spec_type(raw: Option<&str>) -> Option<SpeculativeMode> {
    match raw {
        Some("ngram-simple") => Some(SpeculativeMode::NgramSimple),
        Some("draft-mtp") => Some(SpeculativeMode::DraftMtp),
        Some("ngram-mod") => Some(SpeculativeMode::NgramMod),
        Some("off") => Some(SpeculativeMode::Off),
        _ => None,
    }
}

pub fn normalize_engine_config(raw: Option<&EngineConfig>) -> NormalizedEngineConfig {
    let default_cfg = EngineConfig::default();
    let raw = raw.unwrap_or(&default_cfg);
    let preferred_engine = raw.preferred_engine.unwrap_or(PreferredEngine::Auto);
    let server_path = raw
        .server_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let device = raw
        .device
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let n_gpu_layers = raw.n_gpu_layers.filter(|&n| n >= 0).map(|n| n as usize);
    let cpu_moe_layers = raw.cpu_moe_layers.filter(|&n| n >= 0).map(|n| n as usize);
    let strict_accuracy = (raw.strict_accuracy == Some(true)).then_some(true);
    let threads = raw.threads.filter(|&n| n > 0).map(|n| n as usize);
    let cache_type_k = raw.cache_type_k.as_deref().and_then(KvType::parse);
    let cache_type_v = raw.cache_type_v.as_deref().and_then(KvType::parse);
    let spec_type = parse_spec_type(raw.spec_type.as_deref());
    let spec_draft_max = raw
        .spec_draft_max
        .filter(|&n| (1..=8).contains(&n))
        .map(|n| n as usize);
    let reasoning_budget = raw.reasoning_budget.filter(|&n| n >= -1).unwrap_or(4096);
    let optimization_mode = raw.optimization_mode;
    let batch_size = raw
        .batch_size
        .filter(|&n| (32..=16384).contains(&n))
        .map(|n| n as usize);
    let ubatch_max = batch_size.unwrap_or(16384) as i64;
    let ubatch_size = raw
        .ubatch_size
        .filter(|&n| n >= 16 && n <= ubatch_max)
        .map(|n| n as usize);
    let flash_attn = raw.flash_attn;
    let (extra_args, blocked_extra_args) =
        strip_blocked_extra_args(&parse_extra_args(raw.extra_args.as_deref()));

    let mut key_obj = serde_json::Map::new();
    if preferred_engine != PreferredEngine::Auto {
        if let Ok(v) = serde_json::to_value(preferred_engine) {
            key_obj.insert("preferredEngine".to_string(), v);
        }
    }
    if let Some(ref v) = server_path {
        key_obj.insert(
            "serverPath".to_string(),
            serde_json::Value::String(v.clone()),
        );
    }
    if let Some(ref v) = device {
        key_obj.insert("device".to_string(), serde_json::Value::String(v.clone()));
    }
    if let Some(v) = n_gpu_layers {
        key_obj.insert("nGpuLayers".to_string(), serde_json::Value::from(v));
    }
    if let Some(v) = cpu_moe_layers {
        key_obj.insert("cpuMoeLayers".to_string(), serde_json::Value::from(v));
    }
    if let Some(v) = threads {
        key_obj.insert("threads".to_string(), serde_json::Value::from(v));
    }
    if let Some(v) = cache_type_k {
        key_obj.insert(
            "cacheTypeK".to_string(),
            serde_json::Value::String(v.as_str().to_string()),
        );
    }
    if let Some(v) = cache_type_v {
        key_obj.insert(
            "cacheTypeV".to_string(),
            serde_json::Value::String(v.as_str().to_string()),
        );
    }
    if strict_accuracy == Some(true) {
        key_obj.insert("strictAccuracy".to_string(), serde_json::Value::Bool(true));
    }
    if let Some(v) = spec_type {
        if let Ok(val) = serde_json::to_value(v) {
            key_obj.insert("specType".to_string(), val);
        }
    }
    if spec_type == Some(SpeculativeMode::DraftMtp) {
        if let Some(v) = spec_draft_max {
            key_obj.insert("specDraftMax".to_string(), serde_json::Value::from(v));
        }
    }
    key_obj.insert(
        "reasoningBudget".to_string(),
        serde_json::Value::from(reasoning_budget),
    );
    key_obj.insert(
        "extraArgs".to_string(),
        serde_json::Value::Array(
            extra_args
                .iter()
                .map(|s| serde_json::Value::String(s.clone()))
                .collect(),
        ),
    );
    if let Some(v) = optimization_mode {
        if let Ok(val) = serde_json::to_value(v) {
            key_obj.insert("optimizationMode".to_string(), val);
        }
    }
    if let Some(v) = batch_size {
        key_obj.insert("batchSize".to_string(), serde_json::Value::from(v));
    }
    if let Some(v) = ubatch_size {
        key_obj.insert("ubatchSize".to_string(), serde_json::Value::from(v));
    }
    if let Some(v) = flash_attn {
        if let Ok(val) = serde_json::to_value(v) {
            key_obj.insert("flashAttn".to_string(), val);
        }
    }
    let key = serde_json::Value::Object(key_obj).to_string();

    NormalizedEngineConfig {
        preferred_engine,
        server_path,
        device,
        n_gpu_layers,
        cpu_moe_layers,
        threads,
        cache_type_k,
        cache_type_v,
        strict_accuracy,
        spec_type,
        spec_draft_max,
        reasoning_budget,
        extra_args,
        blocked_extra_args,
        optimization_mode,
        batch_size,
        ubatch_size,
        flash_attn,
        key,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingLevel {
    Off,
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
    Max,
    On,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningMode {
    On,
    Off,
    Auto,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ThinkingPreset {
    pub id: ThinkingLevel,
    pub label: &'static str,
    pub short: &'static str,
    pub detail: &'static str,
    pub reasoning: ReasoningMode,
    pub budget: i64,
    pub max_output_tokens: usize,
}

pub const THINKING_PRESETS: [ThinkingPreset; 8] = [
    ThinkingPreset {
        id: ThinkingLevel::Off,
        label: "Off",
        short: "Off",
        detail: "No internal reasoning",
        reasoning: ReasoningMode::Off,
        budget: 0,
        max_output_tokens: 4096,
    },
    ThinkingPreset {
        id: ThinkingLevel::On,
        label: "On",
        short: "On",
        detail: "Model reasoning enabled",
        reasoning: ReasoningMode::Auto,
        budget: 4096,
        max_output_tokens: 8192,
    },
    ThinkingPreset {
        id: ThinkingLevel::Minimal,
        label: "Minimal",
        short: "Min",
        detail: "Light reasoning",
        reasoning: ReasoningMode::Auto,
        budget: 256,
        max_output_tokens: 4096,
    },
    ThinkingPreset {
        id: ThinkingLevel::Low,
        label: "Low",
        short: "Low",
        detail: "Brief reasoning",
        reasoning: ReasoningMode::Auto,
        budget: 512,
        max_output_tokens: 4096,
    },
    ThinkingPreset {
        id: ThinkingLevel::Medium,
        label: "Medium",
        short: "Med",
        detail: "Balanced reasoning",
        reasoning: ReasoningMode::Auto,
        budget: 1024,
        max_output_tokens: 4096,
    },
    ThinkingPreset {
        id: ThinkingLevel::High,
        label: "High",
        short: "High",
        detail: "Deeper reasoning",
        reasoning: ReasoningMode::Auto,
        budget: 4096,
        max_output_tokens: 8192,
    },
    ThinkingPreset {
        id: ThinkingLevel::Xhigh,
        label: "Extra High",
        short: "XHigh",
        detail: "Extended reasoning",
        reasoning: ReasoningMode::Auto,
        budget: 8192,
        max_output_tokens: 12288,
    },
    ThinkingPreset {
        id: ThinkingLevel::Max,
        label: "Max",
        short: "Max",
        detail: "Highest reasoning",
        reasoning: ReasoningMode::On,
        budget: -1,
        max_output_tokens: 16384,
    },
];

pub fn resolve_thinking(level: Option<&str>) -> &'static ThinkingPreset {
    match level {
        Some("off") => &THINKING_PRESETS[0],
        Some("on") => &THINKING_PRESETS[1],
        Some("minimal") => &THINKING_PRESETS[2],
        Some("low") => &THINKING_PRESETS[3],
        Some("medium") => &THINKING_PRESETS[4],
        Some("high") => &THINKING_PRESETS[5],
        Some("xhigh") => &THINKING_PRESETS[6],
        Some("max") => &THINKING_PRESETS[7],
        _ => &THINKING_PRESETS[4],
    }
}

pub fn resolve_context(requested: Option<f64>, recommended: usize) -> Result<usize, CatalogError> {
    let Some(value) = requested else {
        return Ok(recommended);
    };
    if !value.is_finite()
        || value.fract() != 0.0
        || value < MIN_CONTEXT as f64
        || value > MAX_CONTEXT as f64
    {
        return Err(CatalogError::InvalidContextSize);
    }
    Ok(value as usize)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LegacyRecommendation {
    pub recommended: &'static str,
    pub context: usize,
}

/// Legacy two-model API. Desktop consumers use `recommendations::rank_quants`.
pub fn recommend(ram_mb: f64, available_mb: f64, free_dedicated_mb: f64) -> LegacyRecommendation {
    let fits_spark = (free_dedicated_mb >= 4608.0 && ram_mb >= 8000.0)
        || (ram_mb >= 12000.0 && available_mb >= 6500.0);
    LegacyRecommendation {
        recommended: if fits_spark { "spark" } else { "lfm" },
        context: if fits_spark && free_dedicated_mb >= 4608.0 {
            16384
        } else {
            8192
        },
    }
}

/// Automatically quantize KV cache on constrained dedicated GPUs (`<= 8 GiB` free)
/// at long contexts (`>= 16K`) to prevent VRAM exhaustion.
pub fn recommended_kv_cache(free_dedicated_mb: f64, context_size: f64) -> Option<KvType> {
    if !free_dedicated_mb.is_finite()
        || !context_size.is_finite()
        || free_dedicated_mb <= 0.0
        || free_dedicated_mb > 8192.0
        || context_size < 16384.0
    {
        return None;
    }
    Some(KvType::Q8_0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct KvAttempt {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_type_k: Option<KvType>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_type_v: Option<KvType>,
    pub auto: bool,
}

/// Ordered KV-cache attempt plan that preserves the user's chosen context size.
/// - Constrained GPUs (`<= 8 GiB` free) at `>= 16K`: `q8_0 -> q4_0 -> f16` (or `q8_0 -> f16` with `strict_accuracy`)
/// - Spacious GPUs (`> 8 GiB` free) at `>= 64K`: `f16 -> q8_0 -> q4_0` (or `f16 -> q8_0` with `strict_accuracy`)
/// - Small contexts (`< 16K`) or CPU: default `f16` only.
pub fn build_kv_fallback_plan(
    free_dedicated_mb: f64,
    context_size: f64,
    explicit_cache_type_k: Option<KvType>,
    explicit_cache_type_v: Option<KvType>,
    has_extra_kv_flag: bool,
    strict_accuracy: bool,
) -> Vec<KvAttempt> {
    if has_extra_kv_flag || explicit_cache_type_k.is_some() || explicit_cache_type_v.is_some() {
        return vec![KvAttempt {
            cache_type_k: explicit_cache_type_k,
            cache_type_v: explicit_cache_type_v,
            auto: false,
        }];
    }
    if !free_dedicated_mb.is_finite() || !context_size.is_finite() || free_dedicated_mb <= 0.0 {
        return vec![KvAttempt {
            cache_type_k: None,
            cache_type_v: None,
            auto: false,
        }];
    }
    if free_dedicated_mb <= 8192.0 && context_size >= 16384.0 {
        if strict_accuracy {
            return vec![
                KvAttempt {
                    cache_type_k: Some(KvType::Q8_0),
                    cache_type_v: Some(KvType::Q8_0),
                    auto: true,
                },
                KvAttempt {
                    cache_type_k: None,
                    cache_type_v: None,
                    auto: false,
                },
            ];
        }
        return vec![
            KvAttempt {
                cache_type_k: Some(KvType::Q8_0),
                cache_type_v: Some(KvType::Q8_0),
                auto: true,
            },
            KvAttempt {
                cache_type_k: Some(KvType::Q4_0),
                cache_type_v: Some(KvType::Q4_0),
                auto: true,
            },
            KvAttempt {
                cache_type_k: None,
                cache_type_v: None,
                auto: false,
            },
        ];
    }
    if free_dedicated_mb > 8192.0 && context_size >= 65536.0 {
        if strict_accuracy {
            return vec![
                KvAttempt {
                    cache_type_k: None,
                    cache_type_v: None,
                    auto: false,
                },
                KvAttempt {
                    cache_type_k: Some(KvType::Q8_0),
                    cache_type_v: Some(KvType::Q8_0),
                    auto: true,
                },
            ];
        }
        return vec![
            KvAttempt {
                cache_type_k: None,
                cache_type_v: None,
                auto: false,
            },
            KvAttempt {
                cache_type_k: Some(KvType::Q8_0),
                cache_type_v: Some(KvType::Q8_0),
                auto: true,
            },
            KvAttempt {
                cache_type_k: Some(KvType::Q4_0),
                cache_type_v: Some(KvType::Q4_0),
                auto: true,
            },
        ];
    }
    vec![KvAttempt {
        cache_type_k: None,
        cache_type_v: None,
        auto: false,
    }]
}

pub fn is_mmproj_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    static MMPROJ_RE: OnceLock<Regex> = OnceLock::new();
    let re = MMPROJ_RE.get_or_init(|| {
        Regex::new(r"(?i)(?:^|[-_.])mmproj(?:[-_.]|$)").expect("valid mmproj regex")
    });
    name.to_ascii_lowercase().ends_with(".gguf") && re.is_match(name)
}

fn model_tokens(file_name: &str) -> BTreeSet<String> {
    static SKIP_RE: OnceLock<Regex> = OnceLock::new();
    let skip_re = SKIP_RE.get_or_init(|| {
        Regex::new(r"^(?:mmproj|gguf|q\d.*|iq\d.*|f16|f32|bf16|fp16|instruct|chat|it)$")
            .expect("valid skip token regex")
    });
    let stem = file_name
        .strip_suffix(".gguf")
        .or_else(|| file_name.strip_suffix(".GGUF"))
        .unwrap_or_else(|| {
            if file_name.len() >= 5
                && file_name[file_name.len() - 5..].eq_ignore_ascii_case(".gguf")
            {
                &file_name[..file_name.len() - 5]
            } else {
                file_name
            }
        });
    stem.to_ascii_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| t.len() >= 2 && !skip_re.is_match(t))
        .map(ToOwned::to_owned)
        .collect()
}

/// GGUF magic/version check delegating to `runtime::gguf::validate_gguf_header`.
pub fn check_gguf_header(path: &Path, skip_extension_check: bool) -> Result<(), CatalogError> {
    crate::runtime::gguf::validate_gguf_header(path, skip_extension_check).map_err(
        |err| match err {
            crate::runtime::gguf::GgufError::Io(io_err) => CatalogError::Io(io_err),
            crate::runtime::gguf::GgufError::Corrupt(msg) if msg.contains("Choose a GGUF file") => {
                CatalogError::NotGgufFile
            }
            _ => CatalogError::InvalidGgufHeader,
        },
    )
}

pub fn find_mmproj_for_model(model_path: &Path) -> Option<PathBuf> {
    let dir = model_path.parent()?;
    let self_name = model_path
        .file_name()
        .and_then(|n| n.to_str())?
        .to_ascii_lowercase();
    let entries = fs::read_dir(dir).ok()?;
    let mut candidates = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if name_str.to_ascii_lowercase() == self_name {
            continue;
        }
        let full = entry.path();
        if !is_mmproj_file(&full) {
            continue;
        }
        if check_gguf_header(&full, false).is_ok() {
            candidates.push(full);
        }
    }
    if candidates.is_empty() {
        return None;
    }
    if candidates.len() == 1 {
        let candidate = candidates.into_iter().next()?;
        let target = model_tokens(model_path.file_name()?.to_str()?);
        let cand_tokens = model_tokens(candidate.file_name()?.to_str()?);
        let shares_token = cand_tokens.iter().any(|t| target.contains(t));
        if shares_token {
            return Some(candidate);
        }
        // Only auto-attach an untagged lone mmproj when this model is the sole model GGUF in the directory.
        let other_models = fs::read_dir(dir)
            .ok()?
            .flatten()
            .filter(|entry| {
                let p = entry.path();
                p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                    && !is_mmproj_file(&p)
                    && entry
                        .file_name()
                        .to_str()
                        .is_some_and(|n| !n.eq_ignore_ascii_case(&self_name))
            })
            .count();
        return (other_models == 0).then_some(candidate);
    }
    let target = model_tokens(model_path.file_name()?.to_str()?);
    let mut best: Option<(PathBuf, usize)> = None;
    let mut tied = false;
    for candidate in candidates {
        let Some(name) = candidate.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let score = model_tokens(name)
            .iter()
            .filter(|t| target.contains(*t))
            .count();
        match best {
            None => {
                best = Some((candidate, score));
                tied = false;
            }
            Some((_, best_score)) if score > best_score => {
                best = Some((candidate, score));
                tied = false;
            }
            Some((_, best_score)) if score == best_score => {
                tied = true;
            }
            _ => {}
        }
    }
    match best {
        Some((path, score)) if score > 0 && !tied => Some(path),
        _ => None,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiskSpaceCheck {
    pub available_bytes: u64,
    pub required_bytes: u64,
    pub reserve_bytes: u64,
    pub ok: bool,
}

pub fn evaluate_disk_space(
    available_bytes: u64,
    required_bytes: u64,
    reserve_bytes: Option<u64>,
) -> DiskSpaceCheck {
    let safe_reserve = reserve_bytes.unwrap_or_else(|| {
        const MAX_RESERVE: u64 = 256 * 1024 * 1024;
        MAX_RESERVE.min((required_bytes as f64 * 0.02).floor() as u64)
    });
    DiskSpaceCheck {
        available_bytes,
        required_bytes,
        reserve_bytes: safe_reserve,
        ok: available_bytes >= required_bytes.saturating_add(safe_reserve),
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Sha256Check {
    pub ok: bool,
    pub actual: String,
}

/// Streaming FIPS 180-4 SHA-256 hasher so multi-GB GGUF files verify with bounded memory.
pub(crate) struct StreamingSha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

impl StreamingSha256 {
    pub(crate) fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buffer: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, word) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(hh);
    }

    pub(crate) fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buffer[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                Self::compress(&mut self.state, &self.buffer);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            Self::compress(&mut self.state, &block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buffer[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub(crate) fn finish_hex(mut self) -> String {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buffer[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buffer[self.buf_len..64] {
                *b = 0;
            }
            Self::compress(&mut self.state, &self.buffer);
            self.buf_len = 0;
        }
        for b in &mut self.buffer[self.buf_len..56] {
            *b = 0;
        }
        self.buffer[56..64].copy_from_slice(&bit_len.to_be_bytes());
        Self::compress(&mut self.state, &self.buffer);
        let mut out = String::with_capacity(64);
        for word in self.state {
            for byte in word.to_be_bytes() {
                let _ = write!(out, "{byte:02x}");
            }
        }
        out
    }
}

pub fn verify_file_sha256(
    file_path: &Path,
    expected_digest: &str,
) -> Result<Sha256Check, CatalogError> {
    let mut file = File::open(file_path)?;
    let mut hasher = StreamingSha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let actual = hasher.finish_hex();
    let ok = actual == expected_digest.trim().to_ascii_lowercase();
    Ok(Sha256Check { ok, actual })
}

pub fn format_download_url(
    base_url: Option<&str>,
    repo: &str,
    revision: &str,
    file: &str,
) -> String {
    let encoded_path = file
        .split('/')
        .map(encode_uri_component)
        .collect::<Vec<_>>()
        .join("/");
    if let Some(base) = base_url {
        let clean = base.trim_end_matches('/');
        format!("{clean}/{repo}/resolve/{revision}/{encoded_path}")
    } else {
        format!("https://huggingface.co/{repo}/resolve/{revision}/{encoded_path}")
    }
}

fn encode_uri_component(segment: &str) -> String {
    let mut out = String::with_capacity(segment.len());
    for byte in segment.bytes() {
        let unreserved = byte.is_ascii_alphanumeric()
            || matches!(
                byte,
                b'-' | b'_' | b'.' | b'!' | b'~' | b'*' | b'\'' | b'(' | b')'
            );
        if unreserved {
            out.push(byte as char);
        } else {
            let _ = write!(out, "%{byte:02X}");
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ShardLinkOutcome {
    Reused,
    Hardlinked,
    Copied,
}

/// Links a split-GGUF shard filename (`target_path`) to a shared canonical shard (`source_path`).
/// Prefers a zero-copy NTFS/POSIX hard link; falls back to copying on cross-volume/permission errors.
pub fn ensure_shared_shard_link(
    source_path: &Path,
    target_path: &Path,
    expected_size: u64,
) -> Result<ShardLinkOutcome, CatalogError> {
    if source_path == target_path {
        return Ok(ShardLinkOutcome::Reused);
    }
    if let Ok(meta) = fs::metadata(target_path) {
        if meta.is_file() && meta.len() == expected_size {
            return Ok(ShardLinkOutcome::Reused);
        }
    }
    let _ = fs::remove_file(target_path);
    match fs::hard_link(source_path, target_path) {
        Ok(()) => Ok(ShardLinkOutcome::Hardlinked),
        Err(err) => {
            let raw = err.raw_os_error();
            let cross_device_or_unsupported = err.kind() == std::io::ErrorKind::PermissionDenied
                || err.kind() == std::io::ErrorKind::Unsupported
                || matches!(raw, Some(18) | Some(17) | Some(1) | Some(95));
            if cross_device_or_unsupported {
                fs::copy(source_path, target_path)?;
                Ok(ShardLinkOutcome::Copied)
            } else {
                Err(CatalogError::Io(err))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::sha256_hex;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(prefix: &str) -> Self {
            let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!("{prefix}-{}-{id}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).expect("create temp dir");
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn is_lower_hex(s: &str, len: usize) -> bool {
        s.len() == len
            && s.bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    }

    #[test]
    fn catalog_integrity_pinned_revisions_sha256_and_shard_sums() {
        assert_eq!(CATALOG.len(), 9);
        let removed = ["gemma4-12b", "ministral-14b", "qwen3-coder-30b"];
        let mut ids = BTreeSet::new();
        for m in CATALOG {
            assert!(
                !removed.contains(&m.id),
                "legacy model {} should stay removed",
                m.id
            );
            assert!(ids.insert(m.id), "duplicate model id {}", m.id);
            assert!(
                is_lower_hex(m.revision, 40),
                "pinned revision required for {}",
                m.id
            );
            assert!(
                !m.quants.is_empty(),
                "at least one quant required for {}",
                m.id
            );
            let mut q_ids = BTreeSet::new();
            for q in m.quants {
                assert!(q_ids.insert(q.id), "duplicate quant {} in {}", q.id, m.id);
                assert!(!q.parts.is_empty());
                let sum: u64 = q
                    .parts
                    .iter()
                    .map(|p| {
                        assert!(p.size > 0, "positive size for {}", p.file);
                        assert!(is_lower_hex(p.digest, 64), "valid sha256 for {}", p.file);
                        p.size
                    })
                    .sum();
                assert_eq!(sum, q.size, "size mismatch for {}/{}", m.id, q.id);
            }
            assert!(q_ids.contains(m.default_quant));
            let def = resolve_quant(m, Some(m.default_quant));
            assert_eq!(def.id, m.default_quant);
        }
    }

    #[test]
    fn catalog_includes_gsq_rco_shared_ngram_table() {
        let gsq = find_catalog_model("qwen4-35b-a3b-gsq-rco").expect("GSQ-RCO entry");
        let iq3 = gsq
            .quants
            .iter()
            .find(|q| q.id == "IQ3_XXS")
            .expect("IQ3_XXS");
        let iq2 = gsq.quants.iter().find(|q| q.id == "IQ2_S").expect("IQ2_S");
        assert_eq!(iq3.parts[1].file, "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf");
        assert_eq!(iq2.parts[1].file, "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf");
        assert_eq!(iq3.parts[1].digest, iq2.parts[1].digest);
        assert_eq!(
            iq3.parts[1].link_as,
            Some("Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf")
        );
        assert_eq!(
            iq2.parts[1].link_as,
            Some("Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf")
        );
    }

    #[test]
    fn quant_fit_and_recommend_quant_match_ts() {
        let spark = find_catalog_model("spark").expect("spark");
        let muse = find_catalog_model("muse-glimmer-30b").expect("muse");
        let qwen4 = find_catalog_model("qwen4-35b-a3b").expect("qwen4");

        // RTX 4050 6 GB VRAM / 16 GB RAM
        assert_eq!(quant_fit(3_543_441_312, 16000.0, 6144.0), QuantFit::Gpu);
        assert_eq!(quant_fit(7_205_246_144, 16000.0, 6144.0), QuantFit::Ram);
        assert_eq!(quant_fit(16_935_316_192, 16000.0, 6144.0), QuantFit::Heavy);
        assert_eq!(recommend_quant(spark, 16000.0, 6144.0), "Q4_K_M");
        assert_eq!(recommend_quant(muse, 16000.0, 6144.0), "IQ3_XXS");
        assert_eq!(recommend_quant(qwen4, 16000.0, 6144.0), "UD-IQ1_S");

        // Spacious 24 GB VRAM / 64 GB RAM
        assert_eq!(recommend_quant(muse, 64000.0, 24576.0), "Q4_K_M");
        assert_eq!(recommend_quant(qwen4, 64000.0, 24576.0), "UD-Q4_K_M");

        let dir = Path::new("models");
        let found = find_catalog_entry_by_path(
            dir,
            &dir.join("Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"),
        )
        .expect("found split shard");
        assert_eq!(found.0.id, "qwen4-35b-a3b");
        assert_eq!(found.1.id, "UD-IQ1_S");
    }

    #[test]
    fn recommend_distinguishes_shared_vs_dedicated_vram() {
        assert_eq!(
            recommend(8000.0, 4000.0, 0.0),
            LegacyRecommendation {
                recommended: "lfm",
                context: 8192
            }
        );
        assert_eq!(recommend(16000.0, 2000.0, 1024.0).recommended, "lfm");
        assert_eq!(
            recommend(16000.0, 7000.0, 0.0),
            LegacyRecommendation {
                recommended: "spark",
                context: 8192
            }
        );
        assert_eq!(
            recommend(16000.0, 4000.0, 5000.0),
            LegacyRecommendation {
                recommended: "spark",
                context: 16384
            }
        );
    }

    #[test]
    fn recommended_kv_cache_and_fallback_plan_match_ts() {
        assert_eq!(recommended_kv_cache(0.0, 8192.0), None);
        assert_eq!(recommended_kv_cache(0.0, 65536.0), None);
        assert_eq!(recommended_kv_cache(-1024.0, 65536.0), None);
        assert_eq!(recommended_kv_cache(f64::NAN, 65536.0), None);
        assert_eq!(recommended_kv_cache(f64::INFINITY, 65536.0), None);
        assert_eq!(recommended_kv_cache(6144.0, f64::NAN), None);
        assert_eq!(recommended_kv_cache(6144.0, 8192.0), None);
        assert_eq!(recommended_kv_cache(6144.0, 16383.0), None);
        assert_eq!(recommended_kv_cache(6144.0, 16384.0), Some(KvType::Q8_0));
        assert_eq!(recommended_kv_cache(8192.0, 16384.0), Some(KvType::Q8_0));
        assert_eq!(recommended_kv_cache(8193.0, 65536.0), None);

        assert_eq!(
            build_kv_fallback_plan(6144.0, 131072.0, None, None, false, false),
            vec![
                KvAttempt {
                    cache_type_k: Some(KvType::Q8_0),
                    cache_type_v: Some(KvType::Q8_0),
                    auto: true
                },
                KvAttempt {
                    cache_type_k: Some(KvType::Q4_0),
                    cache_type_v: Some(KvType::Q4_0),
                    auto: true
                },
                KvAttempt {
                    cache_type_k: None,
                    cache_type_v: None,
                    auto: false
                },
            ]
        );
        // strict_accuracy removes q4_0 fallback
        assert_eq!(
            build_kv_fallback_plan(6144.0, 65536.0, None, None, false, true),
            vec![
                KvAttempt {
                    cache_type_k: Some(KvType::Q8_0),
                    cache_type_v: Some(KvType::Q8_0),
                    auto: true
                },
                KvAttempt {
                    cache_type_k: None,
                    cache_type_v: None,
                    auto: false
                },
            ]
        );
        assert_eq!(
            build_kv_fallback_plan(12288.0, 131072.0, None, None, false, false),
            vec![
                KvAttempt {
                    cache_type_k: None,
                    cache_type_v: None,
                    auto: false
                },
                KvAttempt {
                    cache_type_k: Some(KvType::Q8_0),
                    cache_type_v: Some(KvType::Q8_0),
                    auto: true
                },
                KvAttempt {
                    cache_type_k: Some(KvType::Q4_0),
                    cache_type_v: Some(KvType::Q4_0),
                    auto: true
                },
            ]
        );
        assert_eq!(
            build_kv_fallback_plan(
                6144.0,
                131072.0,
                Some(KvType::F16),
                Some(KvType::F16),
                false,
                false
            ),
            vec![KvAttempt {
                cache_type_k: Some(KvType::F16),
                cache_type_v: Some(KvType::F16),
                auto: false
            }]
        );
        assert_eq!(
            build_kv_fallback_plan(6144.0, 131072.0, None, None, true, false),
            vec![KvAttempt {
                cache_type_k: None,
                cache_type_v: None,
                auto: false
            }]
        );
        assert_eq!(
            build_kv_fallback_plan(0.0, 131072.0, None, None, false, false),
            vec![KvAttempt {
                cache_type_k: None,
                cache_type_v: None,
                auto: false
            }]
        );
    }

    #[test]
    fn resolve_context_and_thinking_validate_inputs() {
        assert_eq!(resolve_context(None, 16384).expect("default"), 16384);
        assert_eq!(resolve_context(Some(2048.0), 8192).expect("min"), 2048);
        assert_eq!(resolve_context(Some(262144.0), 8192).expect("max"), 262144);
        assert!(resolve_context(Some(0.0), 8192).is_err());
        assert!(resolve_context(Some(1024.0), 8192).is_err());
        assert!(resolve_context(Some(524288.0), 8192).is_err());
        assert!(resolve_context(Some(8192.5), 8192).is_err());
        assert!(resolve_context(Some(f64::NAN), 8192).is_err());
        assert!(CONTEXT_PRESETS.contains(&262144));

        assert_eq!(resolve_thinking(Some("unknown")).id, ThinkingLevel::Medium);
        assert_eq!(resolve_thinking(Some("off")).budget, 0);
        assert_eq!(resolve_thinking(Some("high")).budget, 4096);
        assert!(resolve_thinking(Some("high")).max_output_tokens > 4096);
        assert_eq!(resolve_thinking(Some("max")).budget, -1);
        assert_eq!(resolve_thinking(Some("max")).reasoning, ReasoningMode::On);
    }

    #[test]
    fn parse_extra_args_and_normalize_engine_config_strip_blocked_flags() {
        assert_eq!(
            parse_extra_args(Some("--mlock --ctx-size \"16384\" --lora 'my file.bin'")),
            vec!["--mlock", "--ctx-size", "16384", "--lora", "my file.bin"]
        );
        let cfg = EngineConfig {
            server_path: Some("  C:\\engines\\strata-server.exe  ".to_string()),
            device: Some("Vulkan0".to_string()),
            n_gpu_layers: Some(24),
            cpu_moe_layers: Some(31),
            threads: Some(8),
            cache_type_k: Some("q8_0".to_string()),
            cache_type_v: Some("q8_0".to_string()),
            strict_accuracy: Some(true),
            spec_type: Some("draft-mtp".to_string()),
            spec_draft_max: Some(1),
            reasoning_budget: Some(2048),
            extra_args: Some("--host 0.0.0.0 --mlock --batch-size 512 --webui".to_string()),
            ..Default::default()
        };
        let norm = normalize_engine_config(Some(&cfg));
        assert_eq!(
            norm.server_path.as_deref(),
            Some("C:\\engines\\strata-server.exe")
        );
        assert_eq!(norm.n_gpu_layers, Some(24));
        assert_eq!(norm.cpu_moe_layers, Some(31));
        assert_eq!(norm.strict_accuracy, Some(true));
        assert_eq!(norm.spec_type, Some(SpeculativeMode::DraftMtp));
        assert_eq!(norm.spec_draft_max, Some(1));
        assert_eq!(norm.extra_args, vec!["--mlock", "--batch-size", "512"]);
        assert_eq!(norm.blocked_extra_args, vec!["--host", "--webui"]);

        let bogus = normalize_engine_config(Some(&EngineConfig {
            spec_type: Some("bogus".to_string()),
            spec_draft_max: Some(99),
            ..Default::default()
        }));
        assert_eq!(bogus.spec_type, None);
        assert_eq!(bogus.spec_draft_max, None);
        assert_eq!(bogus.reasoning_budget, 4096);
    }

    #[test]
    fn mmproj_discovery_matches_valid_and_skips_ambiguous_or_corrupt() {
        assert!(is_mmproj_file(Path::new("mmproj-model-f16.gguf")));
        assert!(is_mmproj_file(Path::new("Qwen3.5-VL-mmproj-f16.gguf")));
        assert!(!is_mmproj_file(Path::new("LFM3-1.7B-Q4_K_M.gguf")));

        let dir = TempDir::new("locode-mmproj");
        let gguf = b"GGUF\x03\x00\x00\x00test";
        let main_model = dir.path().join("Qwen3.5-VL-7B-Q4_K_M.gguf");
        fs::write(&main_model, gguf).expect("write main");
        assert!(find_mmproj_for_model(&main_model).is_none());

        let qwen_proj = dir.path().join("mmproj-Qwen3.5-VL-7B-f16.gguf");
        fs::write(&qwen_proj, gguf).expect("write qwen proj");
        assert_eq!(find_mmproj_for_model(&main_model), Some(qwen_proj.clone()));

        let other_proj = dir.path().join("mmproj-Gemma3-4B-f16.gguf");
        fs::write(&other_proj, gguf).expect("write other proj");
        assert_eq!(find_mmproj_for_model(&main_model), Some(qwen_proj));

        let unrelated = dir.path().join("CustomModel-Q4_K_M.gguf");
        fs::write(&unrelated, gguf).expect("write unrelated");
        assert!(find_mmproj_for_model(&unrelated).is_none());

        let bad_dir = TempDir::new("locode-mmproj-bad");
        let bad_model = bad_dir.path().join("VLM.gguf");
        fs::write(&bad_model, gguf).expect("write bad model");
        fs::write(bad_dir.path().join("mmproj-broken.gguf"), b"not gguf").expect("write broken");
        assert!(find_mmproj_for_model(&bad_model).is_none());

        // A lone mmproj must not attach to an unrelated model when another model exists in the folder.
        let shared_dir = TempDir::new("locode-mmproj-shared");
        let vl_model = shared_dir.path().join("LFM3-VL-2B-Q4_K_M.gguf");
        let vl_proj = shared_dir.path().join("mmproj-LFM3-VL-2B-BF16.gguf");
        let text_model = shared_dir.path().join("Spark-4B-Q4_K_M.gguf");
        fs::write(&vl_model, gguf).expect("write vl model");
        fs::write(&vl_proj, gguf).expect("write vl proj");
        fs::write(&text_model, gguf).expect("write text model");
        assert_eq!(find_mmproj_for_model(&vl_model), Some(vl_proj));
        assert!(find_mmproj_for_model(&text_model).is_none());
    }

    #[test]
    fn parse_extra_args_preserves_quoted_spaces() {
        let args = parse_extra_args(Some(
            r#"--override-tensor "blk.0.ffn=CPU" --alias="my model" -t 4"#,
        ));
        assert_eq!(
            args,
            vec![
                "--override-tensor",
                "blk.0.ffn=CPU",
                "--alias=my model",
                "-t",
                "4",
            ]
        );
    }

    #[test]
    fn verify_sha256_streaming_and_shared_shard_link_work() {
        let dir = TempDir::new("locode-shard-link");
        let canonical = dir.path().join("Qwen4-35B-A3B-ngram-Q8_0.gguf");
        let link1 = dir.path().join("IQ3_XXS-00002-of-00002.gguf");
        let link2 = dir.path().join("IQ2_S-00002-of-00002.gguf");
        let mut payload = b"GGUF\x03\x00\x00\x00".to_vec();
        payload.extend_from_slice(&vec![0xAB; 150_000]);
        fs::write(&canonical, &payload).expect("write canonical");

        let expected = sha256_hex(&payload);
        let check = verify_file_sha256(&canonical, &expected).expect("verify");
        assert!(check.ok);
        assert_eq!(check.actual, expected);
        assert!(
            !verify_file_sha256(&canonical, &"0".repeat(64))
                .expect("verify bad")
                .ok
        );

        let r1 = ensure_shared_shard_link(&canonical, &link1, payload.len() as u64).expect("link1");
        assert!(matches!(
            r1,
            ShardLinkOutcome::Hardlinked | ShardLinkOutcome::Copied
        ));
        assert_eq!(
            ensure_shared_shard_link(&canonical, &link1, payload.len() as u64).expect("reuse"),
            ShardLinkOutcome::Reused
        );
        ensure_shared_shard_link(&canonical, &link2, payload.len() as u64).expect("link2");
        fs::remove_file(&link1).expect("remove link1");
        assert_eq!(fs::read(&link2).expect("read link2"), payload);

        let url = format_download_url(None, "repo/name", "rev", "sub/my model.gguf");
        assert_eq!(
            url,
            "https://huggingface.co/repo/name/resolve/rev/sub/my%20model.gguf"
        );
    }

    #[test]
    fn flash_attn_compatibility_forces_on_for_quantized_kv() {
        let forced = resolve_flash_attn_compatibility(
            "cpu",
            Some(KvType::Q8_0),
            Some(KvType::Q8_0),
            Some(FlashAttnMode::Off),
        );
        assert!(forced.enabled);
        assert!(forced.forced_for_quantized_kv);

        let cpu_f16 = resolve_flash_attn_compatibility("cpu", Some(KvType::F16), None, None);
        assert!(!cpu_f16.enabled);
    }
}
