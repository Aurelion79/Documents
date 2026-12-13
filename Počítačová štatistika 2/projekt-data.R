#https://www.kaggle.com/code/sandragracenelson/lung-cancer-prediction/notebook
setwd('C://Users//Marek//OneDrive//Desktop//VŠ_UK//Magisterský//Počítačová štatistika 2//Projekt')
df <- read.csv("survey lung cancer.csv")


str(df)
summary(df)
colSums(is.na(df))  #dataset je čistý, nemá NA hodnoty

head(df)

table(df$SMOKING)
table(df$LUNG_CANCER)

#prekódovanie všetkých binárnych stĺpcov z 1/2 na 0/1
binarystlpce <- c("SMOKING", "YELLOW_FINGERS", "ANXIETY", "PEER_PRESSURE",
                  "CHRONIC.DISEASE", "FATIGUE", "ALLERGY", "WHEEZING",
                  "ALCOHOL.CONSUMING", "COUGHING", "SHORTNESS.OF.BREATH",
                  "SWALLOWING.DIFFICULTY", "CHEST.PAIN")

df[binarystlpce] <- lapply(df[binarystlpce], function(x) x - 1)

#LUNG_CANCER je YES/NO, prevedieme na 1/0
df$LUNG_CANCER <- ifelse(df$LUNG_CANCER == "YES", 1, 0)

#GENDER prevedieme na 0/1
df$GENDER <- ifelse(df$GENDER == "F", 1, 0)  # 0 = muž, 1 = žena

str(df)
table(df$LUNG_CANCER)
table(df$SMOKING)

head(df)
attach(df)
mean(df$AGE)
#Máme pripravené dáta o ľuďoch s rakovinou, alebo bez. POZOR! dátový súbor je nevyvážený...
#0 znamená, že danú kvalitu jedinec nemá, 1 znamená, že danú kvalitu jedinec má.
#Kvality: Pohlavie, Vek, Fajčí, Žlté prsty, Úzkosti, Tlak okolia, Chronická choroba, Únava, Alergia,
#Pískanie pri dýchaní, Užívanie alkoholu, Kašeľ, Dýchavičnosť, Problémy s prehĺtaním, Bolesť na hrudi, Rakovina pľúc

table(df$LUNG_CANCER, df$GENDER)
table(df$LUNG_CANCER, df$SMOKING)
table(df$LUNG_CANCER, df$CHEST.PAIN)
#mozaikové diagramy:
par(mfcol = c(1, 3))
mosaicplot(table(df[, 16], df[, 1]), dir = c("h", "v"), xlab = "Pohlavie", ylab = "Rakovina pľúc", main = "Rakovina pľúc / Pohlavie")
mosaicplot(table(df[, 16], df[, 3]), dir = c("h", "v"), xlab = "Fajčiar", ylab = "Rakovina pľúc", main = "Rakovina pľúc / Fajčiar")
mosaicplot(table(df[, 16], df[, 15]), dir = c("h", "v"), xlab = "Bolesť na hrudi", ylab = "Rakovina pľúc", main = "Rakovina pľúc / Bolesť na hrudi")

orHAT <- function(O)
{
  O[1, 1]*O[2, 2]/(O[1, 2]*O[2, 1])
}
#hodnoty odds ratio:
orHAT(table(df[, 16], df[, 1]))
orHAT(table(df[, 16], df[, 3]))
orHAT(table(df[, 16], df[, 15]))
#tabuľka očakávaní - metóda Pearson
#rakovina pľúc VS pohlavie
O <- table(df$LUNG_CANCER, df$GENDER)
O.. <- sum(table(df$LUNG_CANCER, df$GENDER))
pi. <- apply(table(df$LUNG_CANCER, df$GENDER), FUN = sum, MARGIN = 1) / O..
p.j <- apply(table(df$LUNG_CANCER, df$GENDER), FUN = sum, MARGIN = 2) / O..
E <- O.. * pi. %*% t(p.j)
#pearson bez korekcie:
chisq.test(table(df$LUNG_CANCER, df$GENDER), correct = FALSE)$p.value # p-value 0.2371182
#pearsonov s korekciou:
chisq.test(table(df$LUNG_CANCER, df$GENDER))$p.value # p-value 0.3121527

#rakovina pľúc vs fajčiar
O <- table(df$LUNG_CANCER, df$SMOKING)
O.. <- sum(table(df$LUNG_CANCER, df$SMOKING))
pi. <- apply(table(df$LUNG_CANCER, df$SMOKING), FUN = sum, MARGIN = 1) / O..
p.j <- apply(table(df$LUNG_CANCER, df$SMOKING), FUN = sum, MARGIN = 2) / O..
E <- O.. * pi. %*% t(p.j)
#pearson bez korekcie:
chisq.test(table(df$LUNG_CANCER, df$SMOKING), correct = FALSE)$p.value # p-value 0.3064537
#pearsonov s korekciou:
chisq.test(table(df$LUNG_CANCER, df$SMOKING))$p.value # p-value 0.3953209

#rakovina pľúc vs bolesť na hrudi
O <- table(df$LUNG_CANCER, df$CHEST.PAIN)
O.. <- sum(table(df$LUNG_CANCER, df$CHEST.PAIN))
pi. <- apply(table(df$LUNG_CANCER, df$CHEST.PAIN), FUN = sum, MARGIN = 1) / O..
p.j <- apply(table(df$LUNG_CANCER, df$CHEST.PAIN), FUN = sum, MARGIN = 2) / O..
E <- O.. * pi. %*% t(p.j)
#pearson bez korekcie:
chisq.test(table(df$LUNG_CANCER, df$CHEST.PAIN), correct = FALSE)$p.value # p-value #0.0008145057
#pearsonov s korekciou:
chisq.test(table(df$LUNG_CANCER, df$CHEST.PAIN))$p.value # p-value #0.001496275

#Fisherov exaktný test
fisher.test(table(df$LUNG_CANCER, df$GENDER))$p.value # p-value #0.3034924
fisher.test(table(df$LUNG_CANCER, df$SMOKING))$p.value # p-value #0.3880947
fisher.test(table(df$LUNG_CANCER, df$CHEST.PAIN))$p.value # p-value #0.0009692897

#CMH a Woolf testy
install.packages("vcd")
library(vcd)

#vytvorenie 3D kontingenčnej tabuľky
#riadok (Kašeľ), stĺpec (Rakovina), vrstva (Pohlavie)
tabulka_3d <- table(df[, 12], df[, 16], df$GENDER)


#Woolfov test homogenity
woolf_vysledok <- woolf_test(tabulka_3d)
print(woolf_vysledok)


#CMH test
cmh_vysledok <- mantelhaen.test(tabulka_3d)
print(cmh_vysledok)



#Logistický model
GLMmodel <- glm(LUNG_CANCER ~ 1 + GENDER + AGE + SMOKING + YELLOW_FINGERS + ANXIETY + PEER_PRESSURE + CHRONIC.DISEASE + FATIGUE + ALLERGY + WHEEZING + ALCOHOL.CONSUMING + COUGHING + SHORTNESS.OF.BREATH + SWALLOWING.DIFFICULTY + CHEST.PAIN, family = binomial(link = "logit"))
betaHAT <- GLMmodel$coef
betaHAT
exp(betaHAT) #koľkonásobne sa zmenia šance za časovú jednotku
#COUCHING: 27.42, CHRONIC.DISEASE: 24.33, SWALLOWING.DIFFICULTY: 22.69 -> extrémne efekty, ALE POZOR! Spôsobené tým, že sú dáta nevyvážené (je tu málo ľudí, ktorí tieto symptómy nemajú a zároveň majú rakovinu.)

#Weighted-Logistic regression
#zistíme počty (frekvencie) pre obe skupiny
tabulka_cl <- table(df$LUNG_CANCER)
n_bez_rakoviny <- tabulka_cl["0"]
n_s_rakovinou <- tabulka_cl["1"]
n_celkovo <- nrow(df)

#vypočítame váhy (inverzne k ich zastúpeniu)
#chceme, aby suma váh pre 0 bola rovnaká ako suma váh pre 1
vaha_0 <- n_celkovo / ( 2 * n_bez_rakoviny)
vaha_1 <- n_celkovo / ( 2 * n_s_rakovinou)

#vytvoríme nový stĺpec vo váhach priamo v df
df$vahy_modelu <- ifelse(df$LUNG_CANCER == 1, vaha_1, vaha_0)

#spustíme vážený GLM model pomocou argumentu weights
WeightedModel <- glm(LUNG_CANCER ~ GENDER + AGE + SMOKING + YELLOW_FINGERS + 
                       ANXIETY + PEER_PRESSURE + CHRONIC.DISEASE + FATIGUE + 
                       ALLERGY + WHEEZING + ALCOHOL.CONSUMING + COUGHING + 
                       SHORTNESS.OF.BREATH + SWALLOWING.DIFFICULTY + CHEST.PAIN, 
                     family = binomial(link = "logit"), 
                     data = df,
                     weights = vahy_modelu)

#odhady beta
beta_weighted <- WeightedModel$coefficients
exp(beta_weighted)

#SUBMODEL
#spätná eliminácia na váženom modeli
WeightedSubModel <- step(WeightedModel, direction = "backward")
summary(WeightedSubModel)

#pomery šancí
beta_weighted_submodel <- WeightedSubModel$coefficients
exp(beta_weighted_submodel)
k <- 16
s <- 12
1 - pchisq(WeightedSubModel$deviance - WeightedModel$deviance, df = k-s)

#urobíme waldov test o signafikantnosti parametra pre \beta_1 a pre \beta_10
beta_age <- beta_weighted_submodel["AGE"]
beta_coughing <- beta_weighted_submodel["COUGHING"]
Information_matrix_inverse <- summary(WeightedSubModel)$cov.unscaled
I_age <- sqrt(Information_matrix_inverse["AGE", "AGE"])
I_coughing <- sqrt(Information_matrix_inverse["COUGHING", "COUGHING"])
T_age <- beta_age / I_age
T_coughing <- beta_coughing / I_coughing
p_value_age <- 2*(1 - pnorm(abs(T_age), mean = 0, sd = 1))
p_value_coughing <- 2*(1 - pnorm(abs(T_coughing), mean = 0, sd = 1))

beta_anxiety <- beta_weighted_submodel["ANXIETY"]
I_anxiety <- sqrt(Information_matrix_inverse["ANXIETY", "ANXIETY"])
T_anxiety <- beta_anxiety / I_anxiety
p_value_anxiety <- 2*(1 - pnorm(abs(T_anxiety), mean = 0, sd = 1))

beta_yellow_fingers <- beta_weighted_submodel["YELLOW_FINGERS"]
I_yellow_fingers <- sqrt(Information_matrix_inverse["YELLOW_FINGERS", "YELLOW_FINGERS"])
T_yellow_fingers <- beta_yellow_fingers / I_yellow_fingers
p_value_yellow_fingers <- 2*(1 - pnorm(abs(T_yellow_fingers), mean = 0, sd = 1))

beta_smoking <- beta_weighted_submodel["ALCOHOL.CONSUMING"]
I_smoking <- sqrt(Information_matrix_inverse["ALCOHOL.CONSUMING", "ALCOHOL.CONSUMING"])
T_smoking <- beta_smoking / I_smoking
p_value_smoking <- 2*(1 - pnorm(abs(T_smoking), mean = 0, sd = 1))

beta_smoking <- beta_weighted_submodel["SMOKING"]
I_smoking <- sqrt(Information_matrix_inverse["SMOKING", "SMOKING"])
T_smoking <- beta_smoking / I_smoking
p_value_smoking <- 2*(1 - pnorm(abs(T_smoking), mean = 0, sd = 1))

#výpočet MSE
p_submodel <- predict(WeightedSubModel, type = "response")

Y_skutocnost <- df$LUNG_CANCER

mse_unweighted <- mean((Y_skutocnost - p_submodel)^2)

vahy <- df$vahy_modelu
mse_weighted <- sum(vahy * (Y_skutocnost - p_submodel)^2) / sum(vahy)

#vypočítame MSE modelu ale pomocou krosvalidácie
#rozdelíme dáta na trénovaciu a testovaciu časť 80/20
indexy <- sample(1:nrow(df), size = 0.8 * nrow(df))
train_df <- df[indexy, ]
test_df  <- df[-indexy, ]

set.seed(123)

R <- 1000 #počet opakovaní celej krosvalidácie
k <- 5  #počet foldov

#do tejto matice uložíme hodnoty MSE pre všetky behy, teda 5000 hodnôt
vsetky_mse <- matrix(NA, nrow = R, ncol = k)

n <- nrow(train_df)

for(r in 1:R) {
  #v každom opakovaní nanovo náhodne premiešame riadky a priradíme im folds
  premiesane_indexy <- sample(1:n)
  folds <- cut(1:n, breaks = k, labels = FALSE)
  
  for(i in 1:k) {
    #vyberieme testovacie indexy
    test_idx <- premiesane_indexy[which(folds == i)]
    #zadáme validačnú (tam testujeme - vypočítavame betu) a trénovaciu sadu
    validacna_sada <- train_df[test_idx, ]
    trenovacia_sada <- train_df[-test_idx, ]
    
    #prepočítanie váh na trénovacej sade
    tab_t <- table(trenovacia_sada$LUNG_CANCER)
    w0 <- nrow(trenovacia_sada) / (2 * tab_t["0"])
    w1 <- nrow(trenovacia_sada) / (2 * tab_t["1"])
    trenovacia_sada$vahy_cv <- ifelse(trenovacia_sada$LUNG_CANCER == 1, w1, w0)
    
    #trénovanie modelu
    model_cv <- glm(LUNG_CANCER ~ AGE + SMOKING + YELLOW_FINGERS + ANXIETY + 
                      PEER_PRESSURE + CHRONIC.DISEASE + FATIGUE + ALLERGY + 
                      ALCOHOL.CONSUMING + COUGHING + SWALLOWING.DIFFICULTY, 
                    family = binomial(link = "logit"), 
                    data = trenovacia_sada, 
                    weights = vahy_cv)
    
    #modelové predikcie rakoviny 
    predikcie <- predict(model_cv, newdata = validacna_sada, type = "response")
    
    #opäť výpočet váh do váženého MSE
    tab_v <- table(validacna_sada$LUNG_CANCER)
    w0_v <- nrow(validacna_sada) / (2 * tab_v["0"])
    w1_v <- nrow(validacna_sada) / (2 * tab_v["1"])
    vahy_validacie <- ifelse(validacna_sada$LUNG_CANCER == 1, w1_v, w0_v)
    
    #výpočet váženáho MSE pre daný fold
    vsetky_mse[r, i] <- sum(vahy_validacie * (validacna_sada$LUNG_CANCER - predikcie)^2) / sum(vahy_validacie)
  }
}

#priemerné hodnoty MSE cez všetkých 1000 simulácií
priemerne_fold_mse <- colMeans(vsetky_mse)
#priemerné MSE pre fold 1 až 5 po 1000 opakovaniach
print(priemerne_fold_mse)




#nakoniec natrénujeme model na celej trénovacej sade a spočítame MSE na testovacej sade
tab_train_full <- table(train_df$LUNG_CANCER)
w0_train_full <- nrow(train_df) / (2 * tab_train_full["0"])
w1_train_full <- nrow(train_df) / (2 * tab_train_full["1"])
train_df$vahy_full <- ifelse(train_df$LUNG_CANCER == 1, w1_train_full, w0_train_full)

Final_Model <- glm(LUNG_CANCER ~ AGE + SMOKING + YELLOW_FINGERS + ANXIETY + 
                     PEER_PRESSURE + CHRONIC.DISEASE + FATIGUE + ALLERGY + 
                     ALCOHOL.CONSUMING + COUGHING + SWALLOWING.DIFFICULTY, 
                   family = binomial(link = "logit"), 
                   data = train_df, 
                   weights = vahy_full)
weights_CV <- Final_Model$coefficients
exp_weights_CV <- exp(weights_CV)

p_final_test <- predict(Final_Model, newdata = test_df, type = "response")

tab_test <- table(test_df$LUNG_CANCER)
w0_test <- nrow(test_df) / (2 * tab_test["0"])
w1_test <- nrow(test_df) / (2 * tab_test["1"])
vahy_test <- ifelse(test_df$LUNG_CANCER == 1, w1_test, w0_test)

Y_test <- test_df$LUNG_CANCER
final_test_mse <- sum(vahy_test * (Y_test - p_final_test)^2) / sum(vahy_test)


#Nakoniec testujeme závislosť rakoviny od coughing (koreláciu)
set.seed(123) 

#výpočet spearmanovho koeficientu na nepermutovaných dátach
rho_real <- cor(df$COUGHING, df$LUNG_CANCER, method = "spearman")

#nastavenie počtu permutácií
B <- 1000000
permutovane_rho <- numeric(B)
zpermutovany_kasel <- df$COUGHING

for(i in 1:B) {
  #náhodne spermutujeme hodnoty coughing
  zpermutovany_kasel <- sample(df$COUGHING)
  
  #vypočítame spearmanov korelačný koeficient pre permutované dáta
  permutovane_rho[i] <- cor(zpermutovany_kasel, df$LUNG_CANCER, method = "spearman")
}

#empiricky zrátame p-hodnotu
pocet_extremov <- sum(abs(permutovane_rho) >= abs(rho_real))
p_value_perm <- (1 + pocet_extremov) / (B + 1)

cat("Reálna Spearmanova korelácia:", rho_real, "\n")
cat("Permutačná p-hodnota korelácie:", p_value_perm, "\n")

#vykreslíme histogram
hist(permutovane_rho, main = "",
     xlab="Hodnoty korelácie v simuláciách", ylab = "Frekvencie", xlim=c(-0.5, max(permutovane_rho, rho_real) + 0.1), 
     col="lightblue", breaks=20)
abline(v = rho_real, col = "red", lwd = 2, lty = 2)
