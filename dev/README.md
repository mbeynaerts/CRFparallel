# Development scripts

Simulation helpers used during development. They are not part of the package
(this folder is listed in `.Rbuildignore`) and depend on the `copula` package.
`SimData()` calls internal package functions, so load the package with
`devtools::load_all()` before sourcing these files.
