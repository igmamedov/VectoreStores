#!/bin/bash

set -e

PROJECT_DIR=${1:-.}

echo "📁 Работаем с директорией: $PROJECT_DIR"

if [ ! -d "$PROJECT_DIR" ]; then
    echo "❌ Ошибка: директория '$PROJECT_DIR' не существует."
    exit 1
fi

echo "🔍 Проверка и установка зависимостей..."

if ! command -v black &> /dev/null; then
    echo "⬇️  Установка black..."
    pip install black
else
    echo "✅ black уже установлен"
fi

if ! command -v flake8 &> /dev/null; then
    echo "⬇️  Установка flake8..."
    pip install flake8
else
    echo "✅ flake8 уже установлен"
fi

if ! command -v isort &> /dev/null; then
    echo "⬇️  Установка isort..."
    pip install isort
else
    echo "✅ isort уже установлен"
fi

echo ""
echo "📝 Создание конфигурационных файлов в $PROJECT_DIR..."

cat > "$PROJECT_DIR/.flake8" <<EOF
[flake8]
ignore = E501
EOF
echo "✅ Файл .flake8 создан"

cat > "$PROJECT_DIR/.isort.cfg" <<EOF
[settings]
multi_line_output=3
known_first_party=project
profile=black
EOF
echo "✅ Файл .isort.cfg создан"

echo ""
echo "🚀 Запуск black..."
black "$PROJECT_DIR"
echo "✅ Код исправлен black"

echo ""
echo "🚀 Запуск isort..."
isort "$PROJECT_DIR" --settings-path="$PROJECT_DIR/.isort.cfg"
echo "✅ Код исправлен isort"

echo ""
echo "🚀 Запуск flake8..."
set +e
flake8 "$PROJECT_DIR" --config="$PROJECT_DIR/.flake8"
set -e
echo "⚠️ Требуется исправить ошибки выше (при наличии)"

echo ""
echo "🧹 Удаляем конфигурационные файлы..."

rm -f "$PROJECT_DIR/.flake8"
rm -f "$PROJECT_DIR/.isort.cfg"

echo "✅ Конфигурационные файлы удалены"
echo "🎉 Готово!"