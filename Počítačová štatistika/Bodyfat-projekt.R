bodyfat <- read.table("C:\\Users\\Marek\\OneDrive\\Desktop\\VŠ UK\\Počítačová štatistika\\bodyfat.txt" , header=TRUE)
attach(bodyfat)

mean(Pct.BF)
mean(Pct.BF[Age < 40])
mean(Pct.BF[Age >= 40])
length(Pct.BF)
length(Pct.BF[Age < 40])
length(Pct.BF[Age >= 40])

deltaPct.BF <- Pct.BF[Age >= 40]-Pct.BF[Age >= 40]


t.test(Pct.BF, alternative="two.sided", mu = 19) #p-value 0.952, confidence interval: (17.99846, 20.06474)

t.test(Pct.BF[Age < 40], Pct.BF[Age >= 40], alternative="less") #p-value: 0.00004343.... veľmi veľmi malé... H_0 zamietame... viac tuku majú muži po 40
#confidence interval: (-inf, -2.574565)