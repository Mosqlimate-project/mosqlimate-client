# [2.8.0](https://github.com/Mosqlimate-project/mosqlimate-client/compare/2.7.0...2.8.0) (2026-12-02)


### Bug Fixes

* **client:** reuse client and honor rate limits across calls ([#115](https://github.com/Mosqlimate-project/mosqlimate-client/issues/115)) ([f36a615](https://github.com/Mosqlimate-project/mosqlimate-client/commit/f36a61521c3d7d562e0ac8c9b2084d81cae968cc))
* run pre--commit ([22dd09d](https://github.com/Mosqlimate-project/mosqlimate-client/commit/22dd09d195698771654b860172225da7d23d60e9))


### Features

* **timesfm:** add timesfm model ([af00df8](https://github.com/Mosqlimate-project/mosqlimate-client/commit/af00df8a06661b27ca01f017de2b2849ee4d9e24))

# [2.7.0](https://github.com/Mosqlimate-project/mosqlimate-client/compare/2.6.0...2.7.0) (2026-10-26)


### Bug Fixes

* **api:** accept state codes and disease aliases ([#109](https://github.com/Mosqlimate-project/mosqlimate-client/issues/109)) ([debb6e4](https://github.com/Mosqlimate-project/mosqlimate-client/commit/debb6e4c7e450d68a943a6c7ebaf1d3bb05b7d92))
* **docs:** pass include_files to package metadata lookup ([8771956](https://github.com/Mosqlimate-project/mosqlimate-client/commit/877195611ee8e75d544367ba6b8fd4118b6d6fbb))
* **forecast:** load XGBoost only when training ([9d973cc](https://github.com/Mosqlimate-project/mosqlimate-client/commit/9d973cc5f12f960d806d07172f871ec21966007a))


### Features

* **forecast:** add quantile predictions to XGBoost ([4776e6f](https://github.com/Mosqlimate-project/mosqlimate-client/commit/4776e6f1dff8d6a88602c775a379121749f5ac94))
* **forecast:** add XGBoost forecast models ([c11f272](https://github.com/Mosqlimate-project/mosqlimate-client/commit/c11f2725a5c10bb678c13ea4c99611a36ac53664))
* **forecast:** make residual XGBoost the default ([ff4d0c4](https://github.com/Mosqlimate-project/mosqlimate-client/commit/ff4d0c4cdefe1eeac2811bc8410f164bddef4caa))
* **tests:** add mock XGBRegressor for training and prediction interval tests ([c583852](https://github.com/Mosqlimate-project/mosqlimate-client/commit/c58385278094d58f0b2489ff4afda884269407ae))
* **tests:** add train_forecast_df fixture and enhance XGBoost tests ([d38d48b](https://github.com/Mosqlimate-project/mosqlimate-client/commit/d38d48b9828361d89877c4e96ea9e0000074a1ec))
* **tests:** mock xgboost module for testing with FakeXGBRegressor ([9b7a37c](https://github.com/Mosqlimate-project/mosqlimate-client/commit/9b7a37cfdb9a2d91d4310d58e9b2e73308fb200c))

# [2.6.0](https://github.com/Mosqlimate-project/mosqlimate-client/compare/2.5.2...2.6.0) (2026-07-15)


### Bug Fixes

* make package compatible with more recent python versions ([5eeb914](https://github.com/Mosqlimate-project/mosqlimate-client/commit/5eeb91412ee2b4c3ed0e706fbbb1a9f662e9c302))
* minor updates ([3893086](https://github.com/Mosqlimate-project/mosqlimate-client/commit/3893086b5682df8feac2066a414ad5b5444d8566))
* mypy errors eliminated ([60673f2](https://github.com/Mosqlimate-project/mosqlimate-client/commit/60673f2d1ebb0a97e4a4fc3715dc65c10aa3766e))


### Features

* **ForecastLSTM:** add forecast lstm model ([a132f54](https://github.com/Mosqlimate-project/mosqlimate-client/commit/a132f54233fdcb794ac35ad5f885d631a759d209))

## [2.5.2](https://github.com/Mosqlimate-project/mosqlimate-client/compare/2.5.1...2.5.2) (2026-06-29)


### Bug Fixes

* **client:** minor fix on async session when creating future tasks ([#101](https://github.com/Mosqlimate-project/mosqlimate-client/issues/101)) ([c0820b4](https://github.com/Mosqlimate-project/mosqlimate-client/commit/c0820b47290ad5b0444a67eba77a105d0603d8d5))

## [2.5.1](https://github.com/Mosqlimate-project/mosqlimate-client/compare/2.5.0...2.5.1) (2026-06-23)


### Bug Fixes

* **users:** fix get rate limit endpoint ([#100](https://github.com/Mosqlimate-project/mosqlimate-client/issues/100)) ([3393f83](https://github.com/Mosqlimate-project/mosqlimate-client/commit/3393f83cd23a98f106b56961014e02036a789687))

# [2.5.0](https://github.com/Mosqlimate-project/mosqlimate-client/compare/2.4.0...2.5.0) (2026-06-23)


### Features

* **api:** include temporary user logic to the client ([#99](https://github.com/Mosqlimate-project/mosqlimate-client/issues/99)) ([0a41ac8](https://github.com/Mosqlimate-project/mosqlimate-client/commit/0a41ac8d24ea30b823b8a85b8bbe03b6cf71dbe9))

# [2.4.0](https://github.com/Mosqlimate-project/mosqlimate-client/compare/2.3.0...2.4.0) (2026-06-19)


### Features

* **datastore:** include endpoint for vegetation ([#98](https://github.com/Mosqlimate-project/mosqlimate-client/issues/98)) ([725fb64](https://github.com/Mosqlimate-project/mosqlimate-client/commit/725fb64a9e124ec464cbeb7a55b00bf55c764363))

# [2.3.0](https://github.com/Mosqlimate-project/mosqlimate-client/compare/2.2.0...2.3.0) (2026-06-16)


### Bug Fixes

* **Prediction:** fix pydantic error on scores field ([#95](https://github.com/Mosqlimate-project/mosqlimate-client/issues/95)) ([a19ebf8](https://github.com/Mosqlimate-project/mosqlimate-client/commit/a19ebf8c7d85a64c87f25d5b662ad86ae3eef37f))


### Features

* **ensemble:** Update ensemble class ([#94](https://github.com/Mosqlimate-project/mosqlimate-client/issues/94)) ([adcebb2](https://github.com/Mosqlimate-project/mosqlimate-client/commit/adcebb2334cea9f98d57a29e14f90d3125cb9507))

# [2.2.0](https://github.com/Mosqlimate-project/mosqlimate-client/compare/2.1.2...2.2.0) (2026-05-27)


### Bug Fixes

* improvments after run pre-commit ([c42f961](https://github.com/Mosqlimate-project/mosqlimate-client/commit/c42f961a8f8982fb4cf8c02e57e45a13892f9c63))


### Features

* **scoring:** improvements in the calculation of parametric distributions ([0026421](https://github.com/Mosqlimate-project/mosqlimate-client/commit/0026421e9de487ba180832babf6d46f883d3bc2e))

## [2.1.2](https://github.com/Mosqlimate-project/mosqlimate-client/compare/2.1.1...2.1.2) (2026-05-06)


### Bug Fixes

* update numpy dep ([#91](https://github.com/Mosqlimate-project/mosqlimate-client/issues/91)) ([4c53f63](https://github.com/Mosqlimate-project/mosqlimate-client/commit/4c53f6317d48410f9013e5eaf55d92df01313ef7))

## [2.1.1](https://github.com/Mosqlimate-project/mosqlimate-client/compare/2.1.0...2.1.1) (2026-04-29)


### Bug Fixes

* replace sprint param by imdc_year ([#90](https://github.com/Mosqlimate-project/mosqlimate-client/issues/90)) ([5e41826](https://github.com/Mosqlimate-project/mosqlimate-client/commit/5e41826a875cfc6f5c775054bcdc671fe537b9cc))

# [2.1.0](https://github.com/Mosqlimate-project/mosqlimate-client/compare/2.0.4...2.1.0) (2026-03-27)


### Features

* **predictions:** move adm_level and disease fields from Model to Prediction ([#87](https://github.com/Mosqlimate-project/mosqlimate-client/issues/87)) ([64ecdb5](https://github.com/Mosqlimate-project/mosqlimate-client/commit/64ecdb5f89e1787b0057657effe241eedf7cccb6))

## [2.0.4](https://github.com/Mosqlimate-project/mosqlimate-client/compare/2.0.3...2.0.4) (2026-03-26)


### Bug Fixes

* **predictions:** implement validate_prediction method and some minor fixes on the package ([#86](https://github.com/Mosqlimate-project/mosqlimate-client/issues/86)) ([67f8112](https://github.com/Mosqlimate-project/mosqlimate-client/commit/67f8112b55e235c078822bf94d5f71eaa543bb75))

## [2.0.3](https://github.com/Mosqlimate-project/mosqlimate-client/compare/2.0.2...2.0.3) (2026-02-24)


### Bug Fixes

* **predictions:** include a PATCH to update prediction's published status ([#83](https://github.com/Mosqlimate-project/mosqlimate-client/issues/83)) ([ab635df](https://github.com/Mosqlimate-project/mosqlimate-client/commit/ab635df608ccb84e6593f5f2928b33259017fd95))

## [2.0.2](https://github.com/Mosqlimate-project/mosqlimate-client/compare/2.0.1...2.0.2) (2026-02-11)


### Bug Fixes

* **predictions:** remove predict_date field ([#82](https://github.com/Mosqlimate-project/mosqlimate-client/issues/82)) ([9c870cb](https://github.com/Mosqlimate-project/mosqlimate-client/commit/9c870cb83a4f71c7d4ea83d6bf455151ce8f1bf6))

## [2.0.1](https://github.com/Mosqlimate-project/mosqlimate-client/compare/2.0.0...2.0.1) (2026-02-11)


### Bug Fixes

* **docs:** fix errors on API notebooks ([#81](https://github.com/Mosqlimate-project/mosqlimate-client/issues/81)) ([2e0d9ec](https://github.com/Mosqlimate-project/mosqlimate-client/commit/2e0d9ec96a66bd43517d1c2fc90005fbf393aba6))

# [2.0.0](https://github.com/Mosqlimate-project/mosqlimate-client/compare/1.9.3...2.0.0) (2026-02-10)


### Code Refactoring

* **registry:** restructure model endpoints and update client SDK ([#80](https://github.com/Mosqlimate-project/mosqlimate-client/issues/80)) ([a15fa44](https://github.com/Mosqlimate-project/mosqlimate-client/commit/a15fa44a4ebac8d9b07693c14885ebce2a0714a9))


### BREAKING CHANGES

* **registry:** - The API endpoint for retrieving a specific model now uses path
  parameters instead of relying solely on ID or query params.
- Client SDK: functions have been renamed or removed to match the new
  filter schema.
- Client SDK: objects have new required fields and modified signatures.

* refactor: refactor Prediction & PredictionData
* **registry:** v2

Release Notes
---

## [1.9.3](https://github.com/Mosqlimate-project/mosqlimate-client/compare/1.9.2...1.9.3) (2025-05-22)


### Bug Fixes

* **bug:** add jupyter kernel creation ([0210c64](https://github.com/Mosqlimate-project/mosqlimate-client/commit/0210c64732d9d808c83e785650664675ba5e7079))
* **bug:** install R in the runner ([8d50939](https://github.com/Mosqlimate-project/mosqlimate-client/commit/8d50939fb16183a39840b8eaca7f54db4313c24b))
* **bug:** register IR kernel ([c2d1b18](https://github.com/Mosqlimate-project/mosqlimate-client/commit/c2d1b1878b061691f5f6be8daa539166c0d8ac8d))
* **bug:** run R demo ([22c9d20](https://github.com/Mosqlimate-project/mosqlimate-client/commit/22c9d206062432212a4457a8657608beceab99ef))
* **bugs:** docs/tutorials/Using Mosqlient from R.ipynb ([1650594](https://github.com/Mosqlimate-project/mosqlimate-client/commit/16505940f3a2bd0ec262ae6b6596a0e7816cdc86))
* **bug:** solve ci.yml ([9afca98](https://github.com/Mosqlimate-project/mosqlimate-client/commit/9afca9860514ca9697500d9df3e353ba42ecd5e4))
* **registry:** replace ADM_level by adm_level ([#76](https://github.com/Mosqlimate-project/mosqlimate-client/issues/76)) ([1053c26](https://github.com/Mosqlimate-project/mosqlimate-client/commit/1053c26abb10fae40456d3aef241d10df22e9dab))

## [1.9.2](https://github.com/Mosqlimate-project/mosqlimate-client/compare/1.9.1...1.9.2) (2025-04-23)


### Bug Fixes

* **climate:** include climate/weekly endpoint ([#70](https://github.com/Mosqlimate-project/mosqlimate-client/issues/70)) ([d1020f2](https://github.com/Mosqlimate-project/mosqlimate-client/commit/d1020f2fbee85f9acd605122a7ea197f419afb12))

## [1.9.1](https://github.com/Mosqlimate-project/mosqlimate-client/compare/1.9.0...1.9.1) (2025-04-14)


### Bug Fixes

* **mosqlient:** minor issue with apply ensemble ([3f4e730](https://github.com/Mosqlimate-project/mosqlimate-client/commit/3f4e730d44519c8aa58a738f633d8b5d22e0aa0c))
* **mosqlient:** type-checks ([83f2667](https://github.com/Mosqlimate-project/mosqlimate-client/commit/83f26674d26d0b31b67686c500fe20ddc2027fb2))

# [1.9.0](https://github.com/Mosqlimate-project/mosqlimate-client/compare/1.8.1...1.9.0) (2025-04-09)


### Bug Fixes

* **baseline:** solve baseline model to work properly after refactor ([19e8861](https://github.com/Mosqlimate-project/mosqlimate-client/commit/19e8861cc219343ee4fd2378491893c6da6ae860))
* **ci:** change pre-commit instruction ([87e7b16](https://github.com/Mosqlimate-project/mosqlimate-client/commit/87e7b16209ed44a64357ce8cfcae3d489f641afe))
* **ci:** update python version in the ci ([de2eda4](https://github.com/Mosqlimate-project/mosqlimate-client/commit/de2eda4f9dab26060e975d13a7ce56b0d9a434f5))
* **mosqlient:** solve type-checking issues ([a28537c](https://github.com/Mosqlimate-project/mosqlimate-client/commit/a28537c08f85d94807e79b5cad4a326f021d9af1))
* **registry:** solve error in delete ([90aa4a2](https://github.com/Mosqlimate-project/mosqlimate-client/commit/90aa4a2c68d28b065ef7377152bd114f93bb3019))


### Features

* **scoring:** add wis in Scorer class ([915104e](https://github.com/Mosqlimate-project/mosqlimate-client/commit/915104e8cda957cf0a68585e2f193a198efa98d3))
* **scoring:** add wis score and create compability of the scores with the new pred elements ([d02e35f](https://github.com/Mosqlimate-project/mosqlimate-client/commit/d02e35fba96e276429f41f07c4e943797a360d75))

## [1.8.1](https://github.com/Mosqlimate-project/mosqlimate-client/compare/1.8.0...1.8.1) (2025-03-26)


### Performance Improvements

* **ensemble:** improve the ensemble performance ([da12ed9](https://github.com/Mosqlimate-project/mosqlimate-client/commit/da12ed96497dbce668aab2369b93c3de2e419b10))

# [1.8.0](https://github.com/Mosqlimate-project/mosqlimate-client/compare/1.7.3...1.8.0) (2025-03-25)


### Features

* **ensemble:** add module to compute ensemble of predictions based on mix of distributions ([0def6a7](https://github.com/Mosqlimate-project/mosqlimate-client/commit/0def6a7d199dd49c6a3acb6bac5812e4d9f35163))

## [1.7.3](https://github.com/Mosqlimate-project/mosqlimate-client/compare/1.7.2...1.7.3) (2025-02-14)


### Bug Fixes

* **docs:** fix errors on docs/ notebooks ([#55](https://github.com/Mosqlimate-project/mosqlimate-client/issues/55)) ([7242f08](https://github.com/Mosqlimate-project/mosqlimate-client/commit/7242f0866739aaec79c4252d4abeee419d55156a))

## [1.7.2](https://github.com/Mosqlimate-project/mosqlimate-client/compare/1.7.1...1.7.2) (2024-12-19)


### Bug Fixes

* **release:** deploy DOI on Zenodo ([#52](https://github.com/Mosqlimate-project/mosqlimate-client/issues/52)) ([9867ee9](https://github.com/Mosqlimate-project/mosqlimate-client/commit/9867ee9ad84716fdd1a7c9b30b9380f42f35119c))

## [1.7.1](https://github.com/Mosqlimate-project/mosqlimate-client/compare/1.7.0...1.7.1) (2024-12-18)


### Bug Fixes

* **release:** bump version to 1.7.1 (fix) ([#51](https://github.com/Mosqlimate-project/mosqlimate-client/issues/51)) ([37a2e2f](https://github.com/Mosqlimate-project/mosqlimate-client/commit/37a2e2f9b7d3b373d6591835d8ba84871b41137a))

# [1.7.0](https://github.com/Mosqlimate-project/mosqlimate-client/compare/1.6.3...1.7.0) (2024-10-30)


### Features

* **Prediction:** include calculate_score to calculate score for individual Predictions ([#47](https://github.com/Mosqlimate-project/mosqlimate-client/issues/47)) ([87757a0](https://github.com/Mosqlimate-project/mosqlimate-client/commit/87757a0ee8ba198ad8c7839d0dae738fcc50ed2e))

## [1.6.3](https://github.com/Mosqlimate-project/mosqlimate-client/compare/1.6.2...1.6.3) (2024-08-23)


### Bug Fixes

* **version:** bump version to 1.6.3 to apply latest commits on PyPI ([#45](https://github.com/Mosqlimate-project/mosqlimate-client/issues/45)) ([ee5e333](https://github.com/Mosqlimate-project/mosqlimate-client/commit/ee5e333d2f004be406b840f357c6fdfea951f256))

## [1.6.2](https://github.com/Mosqlimate-project/mosqlimate-client/compare/1.6.1...1.6.2) (2024-08-23)


### Bug Fixes

* **PredictionDataRowSchema:** rename columns ([#43](https://github.com/Mosqlimate-project/mosqlimate-client/issues/43)) ([44701bc](https://github.com/Mosqlimate-project/mosqlimate-client/commit/44701bcde2f30260108ec7bf8da651b3d9b672a3))

## [1.6.1](https://github.com/Mosqlimate-project/mosqlimate-client/compare/1.6.0...1.6.1) (2024-08-20)


### Bug Fixes

* **Score:** add a minimum value for the log score ([eea4d9d](https://github.com/Mosqlimate-project/mosqlimate-client/commit/eea4d9d61c0f6632ca4c866211c1c4b9288fef55))

# [1.6.0](https://github.com/Mosqlimate-project/mosqlimate-client/compare/1.5.4...1.6.0) (2024-08-15)


### Bug Fixes

* **Scorer:** allow to compute crps and log score to other confidence levels ([79e3fae](https://github.com/Mosqlimate-project/mosqlimate-client/commit/79e3fae7a99ea527effeed676bcb573978d72f95))


### Features

* **score:** add interval score ([434a2e1](https://github.com/Mosqlimate-project/mosqlimate-client/commit/434a2e19f1e7eb367ea63f6a31ef33bb87699c72))

## [1.5.4](https://github.com/Mosqlimate-project/mosqlimate-client/compare/1.5.3...1.5.4) (2024-08-09)


### Bug Fixes

* **version:** bump version to 1.5.4 to apply latest commits on PyPI ([#38](https://github.com/Mosqlimate-project/mosqlimate-client/issues/38)) ([f11e1c1](https://github.com/Mosqlimate-project/mosqlimate-client/commit/f11e1c1707f070784655ff51f7bd3dc7ef7ede38))

## [1.5.3](https://github.com/Mosqlimate-project/mosqlimate-client/compare/1.5.2...1.5.3) (2024-08-09)


### Bug Fixes

* **Model:** remove author_username parameter from upload_model method ([#36](https://github.com/Mosqlimate-project/mosqlimate-client/issues/36)) ([b089631](https://github.com/Mosqlimate-project/mosqlimate-client/commit/b089631f4b9c82368794c26e540d23e2efc98bf6))

## [1.5.2](https://github.com/Mosqlimate-project/mosqlimate-client/compare/1.5.1...1.5.2) (2024-08-09)


### Bug Fixes

* minor error in score.py ([#35](https://github.com/Mosqlimate-project/mosqlimate-client/issues/35)) ([abfce21](https://github.com/Mosqlimate-project/mosqlimate-client/commit/abfce21cf258a9cfb95d210c6e49852bbc0be056))

## [1.5.1](https://github.com/Mosqlimate-project/mosqlimate-client/compare/1.5.0...1.5.1) (2024-08-09)


### Bug Fixes

* **Scorer:** update Scorer to use Prediction object; pep8 format ([#32](https://github.com/Mosqlimate-project/mosqlimate-client/issues/32)) ([1be71a8](https://github.com/Mosqlimate-project/mosqlimate-client/commit/1be71a8765a39b3edc9ac883400a4bd65a6b3345))

# [1.5.0](https://github.com/Mosqlimate-project/mosqlimate-client/compare/1.4.0...1.5.0) (2024-08-07)


### Features

* **package:** parse JSON objects to pydantic schemas ([#29](https://github.com/Mosqlimate-project/mosqlimate-client/issues/29)) ([f167280](https://github.com/Mosqlimate-project/mosqlimate-client/commit/f16728056289b5be45d3d663d82c5e6c9b52e2a0))

# [1.4.0](https://github.com/Mosqlimate-project/mosqlimate-client/compare/1.3.2...1.4.0) (2024-07-18)


### Features

* **config:** replace env variable by a global setting ([#28](https://github.com/Mosqlimate-project/mosqlimate-client/issues/28)) ([370690e](https://github.com/Mosqlimate-project/mosqlimate-client/commit/370690e0088ec8151337abaa7abf97fb24dae472))

## [1.3.2](https://github.com/Mosqlimate-project/mosqlimate-client/compare/1.3.1...1.3.2) (2024-06-25)


### Bug Fixes

* **update_py_version:** update python version to <3.13 ([5bcaa23](https://github.com/Mosqlimate-project/mosqlimate-client/commit/5bcaa23e059cc34524db1fc555b5d02cf8d0f2b4))

## [1.3.1](https://github.com/Mosqlimate-project/mosqlimate-client/compare/1.3.0...1.3.1) (2024-06-25)


### Bug Fixes

* **post:** restrain prediction data to be a pure json only ([#25](https://github.com/Mosqlimate-project/mosqlimate-client/issues/25)) ([513dec0](https://github.com/Mosqlimate-project/mosqlimate-client/commit/513dec040457d71d9772d12f375e5aff11c771f6))

# [1.3.0](https://github.com/Mosqlimate-project/mosqlimate-client/compare/1.2.3...1.3.0) (2024-06-24)


### Bug Fixes

* **dependencies:** ignore jinja2 problem ([#23](https://github.com/Mosqlimate-project/mosqlimate-client/issues/23)) ([836ade6](https://github.com/Mosqlimate-project/mosqlimate-client/commit/836ade6bf9507fe8f9856fd3b4ad22a935315cdb))
* **post:** fix minor errors in post method ([f3a8616](https://github.com/Mosqlimate-project/mosqlimate-client/commit/f3a861649ef249db649c9d6d4c4b8e9a6ed7bf53))
* **release:** mirror python dependency on conda env & poetry ([#24](https://github.com/Mosqlimate-project/mosqlimate-client/issues/24)) ([9269b3d](https://github.com/Mosqlimate-project/mosqlimate-client/commit/9269b3de933d8e4d066724e4f2c892acc333b1e7))


### Features

* **score:** Add first score module ([0a9c8ed](https://github.com/Mosqlimate-project/mosqlimate-client/commit/0a9c8edd4bd2be791617c95415b65839971c3d42))

## [1.2.3](https://github.com/Mosqlimate-project/mosqlimate-client/compare/1.2.2...1.2.3) (2024-06-19)


### Bug Fixes

* **Prediction:** update post_prediction types to accept only JSON serializable objects ([#21](https://github.com/Mosqlimate-project/mosqlimate-client/issues/21)) ([d286b40](https://github.com/Mosqlimate-project/mosqlimate-client/commit/d286b40cb9b5c38d1fd42a9466a4a09809376923))

## [1.2.2](https://github.com/Mosqlimate-project/mosqlimate-client/compare/1.2.1...1.2.2) (2024-06-17)


### Bug Fixes

* **requests:** include first page on results ([#19](https://github.com/Mosqlimate-project/mosqlimate-client/issues/19)) ([4d6062b](https://github.com/Mosqlimate-project/mosqlimate-client/commit/4d6062bcca12d1d13cfbeefa8cc752d4c88f7dbb))

## [1.2.1](https://github.com/Mosqlimate-project/mosqlimate-client/compare/1.2.0...1.2.1) (2024-06-16)


### Bug Fixes

* **baseline:** remove data loader from arima class ([3868fd3](https://github.com/Mosqlimate-project/mosqlimate-client/commit/3868fd3c2becbbc8b77d690b0392a0032a9a4db3))
* **datastore:** implement pydantic; improve code; improve imports; async vs threads benchmark; high level functions ([#17](https://github.com/Mosqlimate-project/mosqlimate-client/issues/17)) ([7ca74a9](https://github.com/Mosqlimate-project/mosqlimate-client/commit/7ca74a9e535d821120bc95336fbb701bf1eb7be5))

# [1.2.0](https://github.com/Mosqlimate-project/mosqlimate-client/compare/1.1.0...1.2.0) (2024-06-11)


### Bug Fixes

* **registry:** create pydantic type validations; improve registry endpoint; improve struct; include registry.Prediction; include update_model to registry.Model ([#9](https://github.com/Mosqlimate-project/mosqlimate-client/issues/9)) ([7768ee5](https://github.com/Mosqlimate-project/mosqlimate-client/commit/7768ee5ae61d0683f612d6ecdd0e675595e1d91f))


### Features

* **baseline:** first baseline model ([973c2d0](https://github.com/Mosqlimate-project/mosqlimate-client/commit/973c2d0c3d5c56b97971b3f737279a9e4cd69864))

# [1.1.0](https://github.com/Mosqlimate-project/mosqlimate-client/compare/1.0.1...1.1.0) (2024-05-28)


### Features

* **datastore:** Add functions to get the data from the datastore ([#8](https://github.com/Mosqlimate-project/mosqlimate-client/issues/8)) ([8573932](https://github.com/Mosqlimate-project/mosqlimate-client/commit/857393242b6b35a915476c1984a38426ab6ab8be))

## [1.0.1](https://github.com/Mosqlimate-project/mosqlimate-client/compare/1.0.0...1.0.1) (2024-05-27)


### Bug Fixes

* **package:** make params parse run after params type checker ([#7](https://github.com/Mosqlimate-project/mosqlimate-client/issues/7)) ([e4d5437](https://github.com/Mosqlimate-project/mosqlimate-client/commit/e4d54370648c8c14ced17be24cad5ef07bc0ce7a))

# 1.0.0 (2024-05-27)


### Bug Fixes

* **package:** add option to change between prod and env environments ([#6](https://github.com/Mosqlimate-project/mosqlimate-client/issues/6)) ([86796ed](https://github.com/Mosqlimate-project/mosqlimate-client/commit/86796ed8c1b370f9f0a1aec977b7eb332aedb02a))

# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](http://keepachangelog.com/en/1.0.0/)
and this project adheres to [Semantic Versioning](http://semver.org/spec/v2.0.0.html).

<!-- insertion marker -->
