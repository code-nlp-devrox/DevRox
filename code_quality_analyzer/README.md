Python:

Install Pycodestyle and Pylint:
`pip install pycodestyle pylint`

JavaScript/TypeScript:

Install Node.js and npm.

Install ESLint globally:
`npm install -g eslint`

Install Airbnb ESLint configuration:
`npx install-peerdeps --global eslint-config-airbnb
`

Java:

Download Checkstyle:
`wget -P static_analysis_tools/ https://github.com/checkstyle/checkstyle/releases/download/checkstyle-8.45.1/checkstyle-8.45.1-all.jar
mv static_analysis_tools/checkstyle-8.45.1-all.jar static_analysis_tools/checkstyle.jar
`

C++:

Download cpplint:
`wget -P static_analysis_tools/ https://raw.githubusercontent.com/cpplint/cpplint/master/cpplint.py
chmod +x static_analysis_tools/cpplint.py
`

Go:

Install golangci-lint:
`
curl -sSfL https://raw.githubusercontent.com/golangci/golangci-lint/master/install.sh | sh -s latest
mv ./bin/golangci-lint static_analysis_tools/golangci-lint/golangci-lint
`
C#:

Install StyleCop.Analyzers via NuGet and configure accordingly.

Ruby:

Install RuboCop:
`gem install rubocop`

Swift:

Install SwiftLint:
`brew install swiftlint`

PHP:

Install PHP-CS-Fixer:

`wget https://cs.symfony.com/download/php-cs-fixer-v2.phar -O php-cs-fixer
chmod +x php-cs-fixer
mv php-cs-fixer static_analysis_tools/php-cs-fixer/php-cs-fixer
`
Kotlin:

Install ktlint:
`curl -sSLO https://github.com/pinterest/ktlint/releases/download/0.41.0/ktlint && chmod a+x ktlint
mv ktlint static_analysis_tools/ktlint/ktlint
`

R: 

Install lintr package in R:
`install.packages("lintr")`

Shell:

Install ShellCheck:

`brew install shellcheck`

Rust:

Install rustfmt:
```rustup component add rustfmt```

Install Scalastyle:

```
wget -P static_analysis_tools/ https://www.scalastyle.org/scalastyle_2.12-1.5.0-batch.jar
mv static_analysis_tools/scalastyle_2.12-1.5.0-batch.jar static_analysis_tools/scalastyle/scalastyle.jar
```