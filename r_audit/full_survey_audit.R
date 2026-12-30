library(survey)

options(survey.lonely.psu = "adjust")

df <- read.csv("data/synthetic_survey.csv")
df <- subset(df, !is.na(wt) & wt > 0)

des <- svydesign(
  ids = ~psu_id,
  strata = ~strata_id,
  weights = ~wt,
  data = df,
  nest = TRUE
)

cat("Degrees of freedom (PSUs - Strata):", degf(des), "\n")
prev_taylor <- svymean(~outcome, design = des, deff = TRUE)
print(prev_taylor)
print(confint(prev_taylor))

fit_glm <- svyglm(
  outcome ~ age + bmi + factor(wealth_idx) + factor(residence) + factor(edu),
  design = des,
  family = quasibinomial()
)
print(summary(fit_glm))

set.seed(42)
rep_des <- as.svrepdesign(des, type = "subbootstrap", replicates = 200)
print(confint(svymean(~outcome, design = rep_des)))
