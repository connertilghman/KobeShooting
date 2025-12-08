suppressPackageStartupMessages({
  library(tidyverse)
  library(vroom)
  library(glmnet)
  library(tidymodels)
  library(patchwork)
  library(ggplot2)
  library(xgboost)
})

kobe <- vroom("data.csv")

ggplot(data = kobe) +
  geom_point(mapping = aes(x = lon, y = lat), color = 'purple')+
  labs(title = "Shot Location")

kobe$matchup = ifelse(str_detect(kobe$matchup, 'vs.'), 'Home', 'Away') 
kobe$shot_distance = sqrt((kobe$loc_x / 10)^2 + (kobe$loc_y / 10)^2)
kobe$angle <- atan2(kobe$loc_y, kobe$loc_x)
kobe$time_remaining <- (kobe$minutes_remaining * 60) + kobe$seconds_remaining
kobe$period <- as.factor(kobe$period)

kobe_important <- kobe |>
  select(-c(
    team_id, team_name, shot_zone_range, lon, lat,
    seconds_remaining, minutes_remaining, game_event_id, game_id,
    game_date, shot_zone_area, shot_zone_basic, loc_x, loc_y
  ))


train <- kobe_important |>
  filter(!is.na(shot_made_flag)) |>
  mutate(shot_made_flag = as.factor(shot_made_flag))

test <- kobe_important |>
  filter(is.na(shot_made_flag))

test_id <- kobe |>
  filter(is.na(shot_made_flag)) |>
  select(shot_id)


kobe_recipe <- recipe(shot_made_flag ~ ., data = train) |>
  step_novel(all_nominal_predictors()) |>
  step_unknown(all_nominal_predictors()) |>
  update_role(shot_id, new_role = "ID") |>
  step_dummy(all_nominal_predictors()) |>
  step_impute_median(all_numeric_predictors())

kobe_recipe_glmnet <- recipe(shot_made_flag ~ ., data = train) |>
  update_role(shot_id, new_role = "ID") |>
  step_novel(all_nominal_predictors()) |>
  step_unknown(all_nominal_predictors()) |>
  step_dummy(all_nominal_predictors()) |>
  step_impute_median(all_numeric_predictors()) |>
  step_zv(all_predictors()) |>
  step_normalize(all_numeric_predictors())

kobe_forest <- rand_forest(mtry = tune(),
                           min_n=tune(),
                           trees= 1000) |>
  set_engine("ranger") |>
  set_mode("classification")

kobe_wf <- workflow() |>
  add_recipe(kobe_recipe) |>
  add_model(kobe_forest)

tuning_grid <- grid_regular(mtry(range = c(1,(ncol(train)-1))),
                            min_n(),
                            levels = 3)

folds <- vfold_cv(train, v = 3, repeats=1)

CV_results_kobe_forest <- kobe_wf |> 
  tune_grid(resamples=folds,
            grid=tuning_grid,
            metrics=metric_set(roc_auc))

rf_best <- CV_results_kobe_forest |>
  select_best(metric = "roc_auc")

rf_final_wf <- kobe_wf |>
  finalize_workflow(rf_best) |>
  fit(data = train)

rf_preds <- rf_final_wf |>
  predict(test, type = "prob")

pred_shots <- rf_preds |> 
  bind_cols(test) |>  
  select(shot_id, .pred_1) |>  
  rename(shot_made_flag = .pred_1)

vroom_write(x=pred_shots, file="./kobe_forest_preds.csv", delim = ",")

xgb_mod <- boost_tree(
  trees = 800,
  mtry = tune(),
  min_n = tune(),
  learn_rate = tune()
) |>
  set_engine("xgboost") |>
  set_mode("classification")

xgb_workflow <- workflow() |>
  add_recipe(kobe_recipe) |>
  add_model(xgb_mod)

xgb_grid <- grid_regular(
  mtry(range = c(1, ncol(train) - 1)),
  min_n(),
  learn_rate(range = c(0.01, 0.3)),
  levels = 3)

xgb_results <- xgb_workflow %>%
  tune_grid(
    resamples = folds,
    grid = xgb_grid,
    metrics = metric_set(roc_auc)
  )

xgb_best <- xgb_results |>
  select_best(metric = "roc_auc")

xgb_final_wf <- xgb_workflow |>
  finalize_workflow(xgb_best) |>
  fit(data = train)

xgb_preds <- xgb_final_wf |>
  predict(test, type = "prob")

pred_shots2 <- xgb_preds |> 
  bind_cols(test) |>  
  select(shot_id, .pred_1) |>  
  rename(shot_made_flag = .pred_1)

vroom_write(x=pred_shots2, file="./kobe_xgb_preds.csv", delim = ",")

glmnet_spec <- logistic_reg(
  mode = "classification",
  penalty = tune(),  
  mixture = tune()   
) |>
  set_engine("glmnet")

glmnet_grid <- grid_regular(
  penalty(range = c(-4, 0), trans = log10_trans()),  
  mixture(range = c(0, 1)),
  levels = 5
)

glmnet_workflow <- workflow() |>
  add_recipe(kobe_recipe_glmnet) |>
  add_model(glmnet_spec)

cv_folds <- vfold_cv(train, v = 5)

glmnet_tune <- tune_grid(
  glmnet_workflow,
  resamples = cv_folds,
  grid = glmnet_grid,
  metrics = metric_set(roc_auc, accuracy)
)

best_params <- select_best(glmnet_tune, metric = "roc_auc")

glmnet_final <- finalize_workflow(glmnet_workflow, best_params) |>
  fit(data = train)

glmnet_preds <- predict(glmnet_final, test, type = "prob") |>
  bind_cols(test) |>  
  select(shot_id, .pred_1) |>  
  rename(shot_made_flag = .pred_1)

vroom_write(x=glmnet_preds, file="./kobe_glmnet_preds.csv", delim = ",")
